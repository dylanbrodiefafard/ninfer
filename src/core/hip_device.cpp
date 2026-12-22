#include "core/hip_device.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

namespace ninfer {
namespace {
void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw HipError(std::string("expert helper HIP: ") + operation + ": " +
                       hipGetErrorString(status));
    }
}

void destroy_check(hipError_t status, const char* operation) noexcept {
    if (status != hipSuccess) {
        std::fprintf(stderr, "expert helper HIP teardown: %s: %s\n", operation,
                     hipGetErrorString(status));
        std::terminate();
    }
}

int current_device() {
    int device = -1;
    check(hipGetDevice(&device), "capture owning device");
    return device;
}

bool complete(hipError_t status) {
    if (status == hipErrorNotReady) { return false; }
    check(status, "completion query");
    return true;
}
} // namespace

HipDevice::HipDevice(std::string_view pci) : pci_(normalize_helper_pci(pci)) {
    if (const hipError_t status = hipDeviceGetByPCIBusId(&ordinal_, pci_.c_str());
        status != hipSuccess) {
        std::string message = std::string("expert helper HIP: select PCI device ") + pci_ + ": " +
                              hipGetErrorString(status);
        // The HIP runtime also applies CUDA_VISIBLE_DEVICES, normally the NVIDIA primary's UUID,
        // as its own device filter; HIP_VISIBLE_DEVICES overrides it.
        if (std::getenv("CUDA_VISIBLE_DEVICES") != nullptr &&
            std::getenv("HIP_VISIBLE_DEVICES") == nullptr) {
            message += "; CUDA_VISIBLE_DEVICES is set and HIP_VISIBLE_DEVICES is not, and HIP "
                       "applies CUDA_VISIBLE_DEVICES as its device filter: set "
                       "HIP_VISIBLE_DEVICES=0 and ROCR_VISIBLE_DEVICES to the helper's ROCm "
                       "UUID (the Uuid of its gfx1201 agent in rocminfo)";
        }
        throw HipError(message);
    }
    bind();
    hipDeviceProp_t properties{};
    check(hipGetDeviceProperties(&properties, ordinal_), "device properties");
    const std::string_view arch(properties.gcnArchName);
    if (arch.substr(0, arch.find(':')) != "gfx1201" || properties.canMapHostMemory == 0) {
        throw HipError("expert helper requires gfx1201 with mapped host memory");
    }
    // HostNativeAtomicSupported describes native CPU/GPU mixed RMW, not this protocol's
    // mapped system-scope GPU atomics. Both devices' exact U64 exchange is qualified with the
    // startup nonce before service readiness; the attribute alone cannot license execution.
}

void HipDevice::bind() const { check(hipSetDevice(ordinal_), "bind device"); }

HipDeviceInfo HipDevice::info() const {
    bind();
    hipDeviceProp_t properties{};
    check(hipGetDeviceProperties(&properties, ordinal_), "device properties");
    HipDeviceInfo result{
        .pci = pci_, .name = properties.name, .architecture = properties.gcnArchName};
    check(hipRuntimeGetVersion(&result.runtime_version), "runtime version");
    check(hipMemGetInfo(&result.free_bytes, &result.total_bytes), "memory info");
    check(hipDeviceGetAttribute(&result.wall_clock_khz, hipDeviceAttributeWallClockRate, ordinal_),
          "wall clock rate");
    return result;
}

HipStream::HipStream() : HipStream(HipStreamPriority::Normal) {}

HipStream::HipStream(HipStreamPriority priority) : device_(current_device()) {
    hipStream_t stream = nullptr;
    if (priority == HipStreamPriority::Normal) {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
    } else {
        int lowest  = 0;
        int highest = 0;
        check(hipDeviceGetStreamPriorityRange(&lowest, &highest), "stream priority range");
        check(hipStreamCreateWithPriority(&stream, hipStreamNonBlocking, highest),
              "create high-priority stream");
    }
    stream_ = stream;
}

HipStream::~HipStream() {
    if (stream_ != nullptr) {
        destroy_check(hipSetDevice(device_), "bind stream owner");
        destroy_check(hipStreamSynchronize(static_cast<hipStream_t>(stream_)), "drain stream");
        destroy_check(hipStreamDestroy(static_cast<hipStream_t>(stream_)), "destroy stream");
    }
}

void HipStream::bind() const { check(hipSetDevice(device_), "bind stream owner"); }

void HipStream::synchronize() const {
    bind();
    check(hipStreamSynchronize(static_cast<hipStream_t>(stream_)), "synchronize stream");
}

bool HipStream::ready() const {
    bind();
    return complete(hipStreamQuery(static_cast<hipStream_t>(stream_)));
}

HipEvent::HipEvent() : device_(current_device()) {
    hipEvent_t event = nullptr;
    check(hipEventCreateWithFlags(&event, hipEventDisableTiming | hipEventBlockingSync),
          "create event");
    event_ = event;
}

HipEvent::~HipEvent() {
    destroy_check(hipSetDevice(device_), "bind event owner");
    destroy_check(hipEventDestroy(static_cast<hipEvent_t>(event_)), "destroy event");
}

void HipEvent::record(const HipStream& stream) {
    check(hipSetDevice(device_), "bind event owner");
    check(hipEventRecord(static_cast<hipEvent_t>(event_), static_cast<hipStream_t>(stream.get())),
          "record event");
}

void HipEvent::wait(const HipStream& stream) const {
    stream.bind();
    check(hipStreamWaitEvent(static_cast<hipStream_t>(stream.get()),
                             static_cast<hipEvent_t>(event_), 0),
          "stream wait for event");
}

void HipEvent::synchronize() const {
    check(hipSetDevice(device_), "bind event owner");
    check(hipEventSynchronize(static_cast<hipEvent_t>(event_)), "synchronize event");
}

bool HipEvent::ready() const {
    check(hipSetDevice(device_), "bind event owner");
    return complete(hipEventQuery(static_cast<hipEvent_t>(event_)));
}

HipBuffer::HipBuffer(std::size_t bytes) : bytes_(bytes), device_(current_device()) {
    if (bytes != 0) {
        const std::string operation =
            "allocate a device buffer of " + std::to_string(bytes) + " bytes";
        check(hipMalloc(&data_, bytes), operation.c_str());
    }
}

HipBuffer::~HipBuffer() {
    if (data_ != nullptr) {
        destroy_check(hipSetDevice(device_), "bind buffer owner");
        destroy_check(hipFree(data_), "free device buffer");
    }
}

HipPinnedBuffer::HipPinnedBuffer(std::size_t bytes) : device_(current_device()) {
    if (bytes == 0) { throw std::invalid_argument("HIP staging buffer cannot be empty"); }
    check(hipHostMalloc(&data_, bytes, hipHostMallocDefault), "allocate pinned staging");
}

HipPinnedBuffer::~HipPinnedBuffer() {
    destroy_check(hipSetDevice(device_), "bind pinned buffer owner");
    destroy_check(hipHostFree(data_), "free pinned staging");
}

HipHostRegistration::HipHostRegistration(void* host, std::size_t bytes)
    : device_(current_device()) {
    check(hipHostRegister(host, bytes, hipHostRegisterMapped), "register CUDA-owned host memory");
    const hipError_t status = hipHostGetDevicePointer(&alias_, host, 0);
    if (status != hipSuccess) {
        destroy_check(hipHostUnregister(host), "roll back host memory registration");
        check(status, "HIP alias of CUDA-owned host memory");
    }
    host_ = host;
}

HipHostRegistration::~HipHostRegistration() {
    destroy_check(hipSetDevice(device_), "bind registration owner");
    destroy_check(hipHostUnregister(host_), "unregister CUDA-owned host memory");
}

HipSharedHostRegistration::HipSharedHostRegistration(void* host, std::size_t bytes,
                                                     std::span<const HipDevice* const> devices)
    : host_(host), bytes_(bytes), devices_(devices.size()) {
    if (devices.empty() || devices.size() > kMaxExpertHelpers || host == nullptr || bytes == 0) {
        throw std::invalid_argument("a shared HIP host registration needs a nonempty range and "
                                    "one or two devices");
    }
    devices.front()->bind();
    device_ = current_device();
    check(hipHostRegister(host, bytes, hipHostRegisterMapped),
          "register CUDA-owned host memory for every helper device");
    for (std::size_t index = 0; index < devices.size(); ++index) {
        try {
            devices[index]->bind();
            check(hipHostGetDevicePointer(&aliases_[index], host, 0),
                  "HIP alias of shared CUDA-owned host memory");
        } catch (...) {
            destroy_check(hipSetDevice(device_), "bind shared registration owner for rollback");
            destroy_check(hipHostUnregister(host), "roll back shared host memory registration");
            throw;
        }
    }
}

HipSharedHostRegistration::~HipSharedHostRegistration() {
    destroy_check(hipSetDevice(device_), "bind shared registration owner");
    destroy_check(hipHostUnregister(host_), "unregister shared CUDA-owned host memory");
}

const void* HipSharedHostRegistration::alias(std::size_t device) const {
    if (device >= devices_) { throw std::out_of_range("shared HIP registration device index"); }
    return aliases_[device];
}

HipGraph::HipGraph(const HipStream& stream) : stream_(stream.get()) {
    stream.bind();
    device_ = current_device();
    check(hipStreamBeginCapture(static_cast<hipStream_t>(stream_), hipStreamCaptureModeThreadLocal),
          "begin capture");
}

HipGraph::~HipGraph() {
    destroy_check(hipSetDevice(device_), "bind graph owner");
    if (capturing_) {
        hipGraph_t abandoned = nullptr;
        const hipError_t status =
            hipStreamEndCapture(static_cast<hipStream_t>(stream_), &abandoned);
        if (status != hipSuccess && status != hipErrorStreamCaptureInvalidated) {
            destroy_check(status, "abort capture");
        }
        if (abandoned != nullptr) {
            destroy_check(hipGraphDestroy(abandoned), "destroy abandoned graph");
        }
        hipStreamCaptureStatus left = hipStreamCaptureStatusNone;
        destroy_check(hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &left),
                      "capture status after abort");
        if (left != hipStreamCaptureStatusNone) {
            std::fputs("expert helper HIP teardown: abort capture: stream still capturing\n",
                       stderr);
            std::terminate();
        }
    }
    if (executable_ != nullptr) {
        destroy_check(hipGraphExecDestroy(static_cast<hipGraphExec_t>(executable_)),
                      "destroy graph executable");
    }
    if (graph_ != nullptr) {
        destroy_check(hipGraphDestroy(static_cast<hipGraph_t>(graph_)), "destroy graph");
    }
}

void HipGraph::instantiate() {
    check(hipSetDevice(device_), "bind graph owner");
    if (!capturing_) { throw std::logic_error("HIP graph is already instantiated"); }
    hipGraph_t graph            = nullptr;
    const hipError_t status     = hipStreamEndCapture(static_cast<hipStream_t>(stream_), &graph);
    graph_                      = graph;
    hipStreamCaptureStatus left = hipStreamCaptureStatusNone;
    check(hipStreamIsCapturing(static_cast<hipStream_t>(stream_), &left), "capture status");
    // A failed end that left the stream capturing stays this object's capture to abort.
    capturing_ = left != hipStreamCaptureStatusNone;
    check(status, "end capture");
    hipGraphExec_t executable = nullptr;
    check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate graph");
    executable_ = executable;
    check(hipGraphUpload(executable, static_cast<hipStream_t>(stream_)), "upload graph");
}

void HipGraph::launch(const HipStream& stream) const {
    check(hipSetDevice(device_), "bind graph owner");
    if (executable_ == nullptr) { throw std::logic_error("HIP graph has no executable"); }
    check(hipGraphLaunch(static_cast<hipGraphExec_t>(executable_),
                         static_cast<hipStream_t>(stream.get())),
          "launch graph");
}

void hip_copy_to_device(void* dst, const void* src, std::size_t bytes, const HipStream& stream) {
    stream.bind();
    check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice,
                         static_cast<hipStream_t>(stream.get())),
          "H2D copy");
}

void hip_copy_to_host(void* dst, const void* src, std::size_t bytes, const HipStream& stream) {
    stream.bind();
    check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost,
                         static_cast<hipStream_t>(stream.get())),
          "D2H copy");
}

void hip_zero(void* dst, std::size_t bytes, const HipStream& stream) {
    stream.bind();
    check(hipMemsetAsync(dst, 0, bytes, static_cast<hipStream_t>(stream.get())),
          "clear device buffer");
}
} // namespace ninfer
