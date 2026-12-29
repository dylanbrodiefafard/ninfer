#include "core/sm_partition.h"

#include "core/device.h"

#include <cuda.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {
namespace {

void check(CUresult result, const char* what) {
    if (result == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    if (cuGetErrorName(result, &name) != CUDA_SUCCESS || name == nullptr) { name = "unknown"; }
    throw std::runtime_error(std::string("SM partition: ") + what + ": " + name);
}

CUgreenCtx green_context(CUdevResource& resource, CUdevice device) {
    CUdevResourceDesc description = nullptr;
    check(cuDevResourceGenerateDesc(&description, &resource, 1), "describe the SMs");
    CUgreenCtx context = nullptr;
    // CUDA 13.1 requires the flag; the default stream stays unused.
    check(cuGreenCtxCreate(&context, description, device, CU_GREEN_CTX_DEFAULT_STREAM),
          "create a green context");
    return context;
}

// Orders two streams by an event of the current, primary context, in both directions, as the owners
// of these streams do. The driver's documentation asks for an event and a stream of one context.
void try_events(CUstream limited) {
    CUevent event   = nullptr;
    CUstream common = nullptr;
    check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING), "create a test event");
    CUresult result = cuStreamCreate(&common, CU_STREAM_NON_BLOCKING);
    for (const auto& [from, to] : {std::pair{limited, common}, std::pair{common, limited}}) {
        if (result == CUDA_SUCCESS) { result = cuEventRecord(event, from); }
        if (result == CUDA_SUCCESS) { result = cuStreamWaitEvent(to, event, 0); }
        if (result == CUDA_SUCCESS) { result = cuStreamSynchronize(to); }
    }
    if (common != nullptr) { static_cast<void>(cuStreamDestroy(common)); }
    static_cast<void>(cuEventDestroy(event));
    check(result, "order streams of both contexts by an event");
}

} // namespace

SmPartition::SmPartition(std::uint32_t sms) {
    int ordinal = 0;
    CUDA_CHECK(cudaGetDevice(&ordinal));
    CUdevice device = 0;
    check(cuDeviceGet(&device, ordinal), "find the device");
    CUdevResource all{};
    check(cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM), "read the SMs");
    if (sms == 0 || sms >= all.sm.smCount) {
        throw std::invalid_argument("SM partition: " + std::to_string(sms) + " of " +
                                    std::to_string(all.sm.smCount) + " SMs");
    }
    CUdevResource limited{};
    CUdevResource rest{};
    unsigned int groups = 1;
    check(cuDevSmResourceSplitByCount(&limited, &groups, &all, &rest, 0, sms), "split the SMs");
    if (groups != 1 || rest.type != CU_DEV_RESOURCE_TYPE_SM || rest.sm.smCount == 0) {
        throw std::invalid_argument("SM partition: " + std::to_string(sms) + " SMs leave no rest");
    }
    try {
        limited_ = {.handle = green_context(limited, device), .sms = limited.sm.smCount};
        rest_    = {.handle = green_context(rest, device), .sms = rest.sm.smCount};
        for (const Side side : {Side::Limited, Side::Rest}) {
            CUstream const stream = create_stream(side, 0);
            try {
                try_events(stream);
            } catch (...) {
                static_cast<void>(cuStreamDestroy(stream));
                throw;
            }
            check(cuStreamDestroy(stream), "destroy a test stream");
        }
    } catch (...) {
        destroy();
        throw;
    }
}

SmPartition::~SmPartition() { destroy(); }

void SmPartition::destroy() noexcept {
    for (Context* context : {&limited_, &rest_}) {
        if (context->handle == nullptr) { continue; }
        static_cast<void>(cuGreenCtxDestroy(static_cast<CUgreenCtx>(context->handle)));
        *context = {};
    }
}

std::uint32_t SmPartition::sms(Side side) const noexcept {
    return side == Side::Limited ? limited_.sms : rest_.sms;
}

cudaStream_t SmPartition::create_stream(Side side, int priority) const {
    const Context& context = side == Side::Limited ? limited_ : rest_;
    CUstream stream        = nullptr;
    check(cuGreenCtxStreamCreate(&stream, static_cast<CUgreenCtx>(context.handle),
                                 CU_STREAM_NON_BLOCKING, priority),
          "create a stream");
    return stream;
}

} // namespace ninfer
