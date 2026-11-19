#include "core/expert_mailbox.h"

#include <hip/hip_runtime.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
__device__ std::uint64_t load(const std::uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ bool failed(const ExpertWireLines& view) {
    return __hip_atomic_load(reinterpret_cast<std::uint32_t*>(&view.failure->code),
                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0 ||
           __hip_atomic_load(reinterpret_cast<std::uint32_t*>(&view.peer_failure->code),
                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
}

__device__ void fail(const ExpertWireLines& view, std::uint32_t layer, ExpertWireError code) {
    // One HIP stream, one leader per serialized kernel; never RMW a CUDA/CPU-owned line.
    // Fatal causes, including a seal timeout, supersede only benign cancellation records.
    const auto own = static_cast<ExpertWireError>(
        __hip_atomic_load(reinterpret_cast<std::uint32_t*>(&view.failure->code), __ATOMIC_ACQUIRE,
                          __HIP_MEMORY_SCOPE_SYSTEM));
    const auto peer = static_cast<ExpertWireError>(
        __hip_atomic_load(reinterpret_cast<std::uint32_t*>(&view.peer_failure->code),
                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM));
    const auto benign = [](ExpertWireError value) {
        return value == ExpertWireError::None || value == ExpertWireError::Cancelled;
    };
    if ((own == ExpertWireError::None && peer == ExpertWireError::None) ||
        (code != ExpertWireError::Cancelled && benign(own) && benign(peer))) {
        view.failure->side     = ExpertWireSide::Hip;
        view.failure->sequence = view.control->sequence;
        view.failure->layer    = layer;
        __threadfence_system();
        __hip_atomic_store(reinterpret_cast<std::uint32_t*>(&view.failure->code),
                           static_cast<std::uint32_t>(code), __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__device__ bool cancelled(const ExpertWireLines& view) {
    return load(&view.cancellation->sequence) == view.control->sequence || failed(view);
}

constexpr std::uint32_t kCopyThreads = 256;

// One CTA of kCopyThreads copies `units` uint4 units: thread i owns units i + k * kCopyThreads.
// Every batch issues its kBatch loads before any of their stores, so a latency-bound mapped
// source keeps kBatch x 4 KiB in flight per CTA instead of the 4 KiB of a load-store loop.
template <std::uint32_t kBatch>
__device__ void copy_units(uint4* __restrict__ destination, const uint4* __restrict__ source,
                           std::uint32_t units) {
    for (std::uint32_t base = threadIdx.x; base < units; base += kBatch * kCopyThreads) {
        uint4 staged[kBatch]{};
#pragma unroll
        for (std::uint32_t k = 0; k < kBatch; ++k) {
            const auto i = base + k * kCopyThreads;
            if (i < units) { staged[k] = source[i]; }
        }
#pragma unroll
        for (std::uint32_t k = 0; k < kBatch; ++k) {
            const auto i = base + k * kCopyThreads;
            if (i < units) { destination[i] = staged[k]; }
        }
    }
}

// uint4 units cover the aligned prefix; the final two I32/FP32 metadata elements of an odd
// compact count (40 N bytes) use scalar copies. Bases are 16-byte aligned; shape products
// <= 48 * 10240 bytes.
__device__ void copy_bytes(void* destination, const void* source, std::uint32_t bytes) {
    copy_units<16>(static_cast<uint4*>(destination), static_cast<const uint4*>(source), bytes / 16);
    auto* tail_dst       = static_cast<std::uint32_t*>(destination);
    const auto* tail_src = static_cast<const std::uint32_t*>(source);
    for (std::uint32_t i = (bytes / 16) * 4 + threadIdx.x; i < bytes / 4; i += kCopyThreads) {
        tail_dst[i] = tail_src[i];
    }
}

// No response to publish ahead of an import (the round's first layer).
constexpr std::uint32_t kNoResponse = 0xFFFFFFFFU;

// Leader only: publishes the response of `layer` for its n compact tokens. The payload rows
// [0, n) were written in place through the HIP alias (ExpertMailboxSlot::partial) by earlier
// kernels of this stream, the helper Op or the qualification store. Stream order completes those
// stores before this kernel starts, and the system-scope release fence ahead of the sequence store
// (gfx12: global_wb scope:SCOPE_SYS, then s_wait_storecnt 0) writes back any of them still held in
// the device L2, so a consumer that acquires the sequence reads the payload. A failed or cancelled
// round publishes Failed; its payload is not licensed whatever it holds.
__device__ void publish_response(ExpertMailboxView view, std::uint32_t layer, std::uint32_t n,
                                 std::uint32_t tokens) {
    if (load(&view.cancellation->sequence) == view.control->sequence) {
        fail(view, layer, ExpertWireError::Cancelled);
    }
    auto* header           = view.slots[layer].response;
    header->version        = kExpertWireVersion;
    header->layer          = layer;
    header->tokens         = tokens;
    header->compact_tokens = n;
    header->status         = failed(view) ? ExpertWireStatus::Failed
                                          : (n == 0 ? ExpertWireStatus::Skip : ExpertWireStatus::Work);
    __threadfence_system();
    __hip_atomic_store(&header->sequence, view.control->sequence, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
}

// One 256-thread CTA per layer. The leader first publishes the previous layer's response (respond
// != kNoResponse; *count still holds that layer's compact count), then performs the bounded
// system acquire of this layer's request; a shared count and barrier transfer acquisition to all
// payload readers. No mapped payload access on SKIP/error. The wall clock has the constant
// frequency queried by the host (not the variable shader clock).
__global__ void __launch_bounds__(kCopyThreads)
    import_packet(ExpertMailboxView view, std::uint32_t layer, std::uint32_t respond, void* x,
                  void* ids, void* weights, std::uint32_t* count, std::uint32_t tokens,
                  std::uint64_t deadline_ticks) {
    __shared__ std::uint32_t n;
    if (threadIdx.x == 0) {
        if (respond != kNoResponse) { publish_response(view, respond, *count, tokens); }
        n                = 0;
        const auto start = static_cast<std::uint64_t>(wall_clock64());
        auto* header     = view.slots[layer].request;
        bool valid       = true;
        while (load(&header->sequence) != view.control->sequence) {
            if (cancelled(view)) {
                fail(view, layer, ExpertWireError::Cancelled);
                valid = false;
                break;
            }
            if (static_cast<std::uint64_t>(wall_clock64()) - start >= deadline_ticks) {
                fail(view, layer, ExpertWireError::Deadline);
                valid = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (valid && !cancelled(view)) {
            if (header->version != kExpertWireVersion || header->layer != layer ||
                header->tokens != tokens || header->tokens != view.control->tokens ||
                header->compact_tokens > tokens ||
                (header->compact_tokens == 0 ? header->status != ExpertWireStatus::Skip
                                             : header->status != ExpertWireStatus::Work)) {
                fail(view, layer, ExpertWireError::Protocol);
            } else {
                n = header->compact_tokens;
            }
        }
        if (cancelled(view)) {
            fail(view, layer, ExpertWireError::Cancelled);
            // Failed T48 imports still have fixed DMA nodes. Seal the source against future
            // writers, joining an already-claimed writer before those DMA nodes may execute.
            __hip_atomic_store(&view.slots[layer].response->copy_guard, view.control->sequence,
                               __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            const auto seal_start = static_cast<std::uint64_t>(wall_clock64());
            while (__hip_atomic_load(&header->copy_guard, __ATOMIC_SEQ_CST,
                                     __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                if (static_cast<std::uint64_t>(wall_clock64()) - seal_start >= deadline_ticks) {
                    // The round is poisoned and count stays zero. Never abort the process for
                    // a failed publisher; fixed DMA bytes cannot license any helper jobs.
                    fail(view, layer, ExpertWireError::Deadline);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            n = 0;
        }
        *count = n;
    }
    __syncthreads();
    if (tokens != 48) {
        copy_bytes(x, view.slots[layer].activations, n * kExpertActivationBytes);
        copy_bytes(ids, view.slots[layer].ids, n * 40);
        copy_bytes(weights, view.slots[layer].weights, n * 40);
    }
}

// One thread publishes the response of `layer` (the round's last), as import_packet does for the
// layers before it.
__global__ void respond_packet(ExpertMailboxView view, std::uint32_t layer,
                               const std::uint32_t* count, std::uint32_t tokens) {
    publish_response(view, layer, *count, tokens);
}

// One 256-thread CTA writes rows [0, *count) of a VRAM partial into the slot's response payload
// through the HIP alias with plain stores, as the helper Op writes it (startup qualification).
__global__ void __launch_bounds__(kCopyThreads)
    store_partial(ExpertMailboxView view, std::uint32_t layer, const void* partial,
                  const std::uint32_t* count) {
    copy_bytes(view.slots[layer].partial, partial, *count * kExpertPartialBytes);
}

// One thread. Bounded wait for prefill request `request`, then *count = tokens when the request is
// the expected well-formed Work packet and 0 after any wait failure or latched error. The wall
// clock has the constant frequency queried by the host.
__global__ void prefill_import_packet(ExpertPrefillView view, std::uint32_t request,
                                      std::uint32_t layer, std::uint32_t tokens,
                                      std::uint32_t* count, std::uint64_t deadline_ticks) {
    const auto* header = view.slots[request % kExpertPrefillRing].request;
    const auto ticket  = expert_prefill_ticket(view.control->sequence, request);
    const auto start   = static_cast<std::uint64_t>(wall_clock64());
    bool valid         = true;
    while (load(&header->sequence) != ticket) {
        if (cancelled(view)) {
            fail(view, layer, ExpertWireError::Cancelled);
            valid = false;
            break;
        }
        if (static_cast<std::uint64_t>(wall_clock64()) - start >= deadline_ticks) {
            fail(view, layer, ExpertWireError::Deadline);
            valid = false;
            break;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    if (valid && cancelled(view)) {
        fail(view, layer, ExpertWireError::Cancelled);
        valid = false;
    }
    if (valid && (header->version != kExpertWireVersion || header->layer != layer ||
                  header->tokens != tokens || header->compact_tokens != tokens ||
                  header->status != ExpertWireStatus::Work)) {
        fail(view, layer, ExpertWireError::Protocol);
        valid = false;
    }
    *count = valid ? tokens : 0;
}

// One thread, after the response payload's DMA completed in stream order. A failed round
// publishes a Failed header so the waiting CUDA side stops instead of timing out.
__global__ void prefill_export_packet(ExpertPrefillView view, std::uint32_t request,
                                      std::uint32_t layer, std::uint32_t tokens,
                                      const std::uint32_t* count) {
    auto* header = view.slots[request % kExpertPrefillRing].response;
    __threadfence_system();
    if (load(&view.cancellation->sequence) == view.control->sequence) {
        fail(view, layer, ExpertWireError::Cancelled);
    }
    header->version        = kExpertWireVersion;
    header->layer          = layer;
    header->tokens         = tokens;
    header->compact_tokens = tokens;
    header->status = (failed(view) || *count != tokens) ? ExpertWireStatus::Failed
                                                        : ExpertWireStatus::Work;
    __threadfence_system();
    __hip_atomic_store(&header->sequence, expert_prefill_ticket(view.control->sequence, request),
                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One CTA reduces an exact position-sensitive U64 checksum, with modular addition. Records are
// 256-byte aligned and their spans are multiples of 8. Shared tree has a barrier at every level.
__global__ void checksum(const std::uint64_t* data, std::size_t words, std::uint64_t* result) {
    __shared__ std::uint64_t sums[256];
    std::uint64_t sum = 0;
    for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
        std::uint64_t v = data[i] ^ static_cast<std::uint64_t>(i);
        v               = (v ^ (v >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        v               = (v ^ (v >> 27U)) * 0x94d049bb133111ebULL;
        sum += v ^ (v >> 31U);
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned step = 128; step != 0; step /= 2) {
        if (threadIdx.x < step) { sums[threadIdx.x] += sums[threadIdx.x + step]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { *result = sums[0]; }
}

void check(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw HipError(std::string("expert mailbox HIP ") + operation + ": " +
                       hipGetErrorString(status));
    }
}

void validate(std::uint32_t layer, std::uint32_t tokens, ExpertMailboxView view) {
    if (layer >= kExpertMailboxLayers || tokens == 0 || tokens > view.capacity) {
        throw std::invalid_argument("expert HIP mailbox shape out of range");
    }
}
} // namespace

void expert_mailbox_hip_import(ExpertMailboxView view, std::uint32_t layer,
                               std::optional<std::uint32_t> respond, void* x, void* ids,
                               void* weights, std::uint32_t* count, std::uint32_t tokens,
                               const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    if (respond.has_value() != (layer != 0) || (respond && *respond + 1 != layer)) {
        throw std::invalid_argument(
            "expert HIP mailbox import must respond for exactly the previous layer");
    }
    int device = 0, khz = 0;
    check(hipGetDevice(&device), "current device");
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device), "wall clock rate");
    if (khz <= 0) { throw HipError("expert helper has no constant wall clock"); }
    const auto ticks = static_cast<std::uint64_t>(khz) * (kExpertLayerDeadlineNs / 1'000'000);
    import_packet<<<1, kCopyThreads, 0, static_cast<hipStream_t>(stream.get())>>>(
        view, layer, respond.value_or(kNoResponse), x, ids, weights, count, tokens, ticks);
    check(hipGetLastError(), "import launch");
    if (tokens == 48) {
        hip_copy_to_device(x, view.slots[layer].host_activations, tokens * kExpertActivationBytes,
                           stream);
        hip_copy_to_device(ids, view.slots[layer].host_ids, static_cast<std::size_t>(tokens) * 40,
                           stream);
        hip_copy_to_device(weights, view.slots[layer].host_weights,
                           static_cast<std::size_t>(tokens) * 40, stream);
    }
}

void expert_mailbox_hip_respond(ExpertMailboxView view, std::uint32_t layer,
                                const std::uint32_t* count, std::uint32_t tokens,
                                const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    respond_packet<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(view, layer, count,
                                                                        tokens);
    check(hipGetLastError(), "respond launch");
}

void expert_mailbox_hip_store_partial(ExpertMailboxView view, std::uint32_t layer,
                                      const void* partial, const std::uint32_t* count,
                                      std::uint32_t tokens, const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    store_partial<<<1, kCopyThreads, 0, static_cast<hipStream_t>(stream.get())>>>(view, layer,
                                                                                  partial, count);
    check(hipGetLastError(), "partial store launch");
}

void expert_mailbox_hip_prefill_import(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       void* activations, void* scales, void* ids, void* weights,
                                       std::uint32_t* count, const HipStream& stream) {
    stream.bind();
    if (!expert_prefill_shape_valid(shape, view.capacity)) {
        throw std::invalid_argument("expert HIP mailbox prefill shape out of range");
    }
    int device = 0, khz = 0;
    check(hipGetDevice(&device), "current device");
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device), "wall clock rate");
    if (khz <= 0) { throw HipError("expert helper has no constant wall clock"); }
    const auto ticks = static_cast<std::uint64_t>(khz) * (kExpertPrefillWaitNs / 1'000'000);
    prefill_import_packet<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(
        view, shape.request, shape.layer, shape.tokens, count, ticks);
    check(hipGetLastError(), "prefill import launch");
    const auto& entry = view.slots[shape.request % kExpertPrefillRing];
    hip_copy_to_device(activations, entry.host_activations,
                       shape.tokens * shape.activation_row_bytes, stream);
    if (shape.row_scales) {
        hip_copy_to_device(scales, entry.host_scales, shape.tokens * kExpertPrefillScaleBytes,
                           stream);
    }
    hip_copy_to_device(ids, entry.host_ids, shape.tokens * kExpertPrefillPlaneBytes, stream);
    hip_copy_to_device(weights, entry.host_weights, shape.tokens * kExpertPrefillPlaneBytes, stream);
}

void expert_mailbox_hip_prefill_export(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       const void* result, const std::uint32_t* count,
                                       const HipStream& stream) {
    stream.bind();
    if (!expert_prefill_shape_valid(shape, view.capacity)) {
        throw std::invalid_argument("expert HIP mailbox prefill shape out of range");
    }
    hip_copy_to_host(view.slots[shape.request % kExpertPrefillRing].host_result, result,
                     shape.tokens * kExpertPrefillResultBytes, stream);
    prefill_export_packet<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(
        view, shape.request, shape.layer, shape.tokens, count);
    check(hipGetLastError(), "prefill export launch");
}

void expert_mailbox_hip_checksum(const void* data, std::size_t bytes, std::uint64_t* result,
                                 const HipStream& stream) {
    stream.bind();
    if (bytes == 0 || bytes % 8 != 0 || reinterpret_cast<std::uintptr_t>(data) % 8 != 0) {
        throw std::invalid_argument("HIP checksum requires nonempty aligned U64 span");
    }
    checksum<<<1, 256, 0, static_cast<hipStream_t>(stream.get())>>>(
        static_cast<const std::uint64_t*>(data), bytes / 8, result);
    check(hipGetLastError(), "checksum launch");
}
} // namespace ninfer
