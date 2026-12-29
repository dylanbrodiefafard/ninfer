#include "core/expert_mailbox.h"

#include "core/expert_mailbox_import_hip.cuh"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
using mailbox_hip::cancelled;
using mailbox_hip::copy_route_planes;
using mailbox_hip::copy_rows;
using mailbox_hip::fail;
using mailbox_hip::failure_code;
using mailbox_hip::import_blocks;
using mailbox_hip::import_codes;
using mailbox_hip::import_count;
using mailbox_hip::kImportThreads;
using mailbox_hip::kImportTokens;
using mailbox_hip::relaxed;

__device__ void fail(const ExpertPrefillView& view, std::uint32_t layer, ExpertWireError code) {
    fail(view, ExpertDecodeRing::Primary, layer, code);
}

// store_partial's single CTA copies response rows in batches of 16 units per thread.
constexpr std::uint32_t kStoreThreads = 256;
constexpr std::uint32_t kStoreBatch   = 16;

// Drain flags of the prefill ticket waits: the host's abort of this round or a fatal code on
// either failure line, never benign cancellation.
__device__ bool aborted(const ExpertWireLines& view, std::uint64_t sequence) {
    const auto host_abort = relaxed(&view.cancellation->abort);
    const auto own = failure_code(view.failure), peer = failure_code(view.peer_failure);
    const bool own_fatal = expert_wire_fatal(own), peer_fatal = expert_wire_fatal(peer);
    return (host_abort == sequence) | own_fatal | peer_fatal;
}

// Grid import_blocks(Route, tokens), block kImportThreads. CTA 0's leader acquires the request;
// other leaders observe the request (Split48) or CTA 0's VRAM handoff (Mapped). The shared count
// and barrier transfer the acquisition to each CTA's payload readers. Mapped copies three planes:
// CTA b owns compact rows [4 b, min(4 b + 4, N)) of activations and optional scales, and the last
// CTA copies the two route planes. A fixed-width DMA packet instead moves all rows after this
// kernel. SKIP and errors never touch mapped payloads.
template <ExpertImportRoute Route>
__global__ void __launch_bounds__(kImportThreads)
    import_packet(ExpertMailboxView view, std::uint32_t layer, std::byte* x, std::byte* scales,
                  void* ids, void* weights, std::uint32_t* count, std::uint64_t* publication,
                  std::uint32_t tokens, mailbox_hip::ImportWaitTicks waits) {
    const auto n = import_count<Route>(view, layer, count, publication, tokens, waits);
    if (expert_request_dma(Route, tokens)) { return; }
    const std::uint32_t first = blockIdx.x * kImportTokens;
    if (first < n) {
        const auto rows = min(n - first, kImportTokens);
        import_codes(view.slots[layer], x, first, rows, view.geometry.activation_bytes);
        if (const std::uint32_t scale_bytes = view.geometry.scale_bytes; scale_bytes != 0) {
            const auto scale_offset = static_cast<std::size_t>(first) * scale_bytes;
            copy_rows<kImportThreads, 1>(
                scales + scale_offset,
                static_cast<const std::byte*>(expert_slot_scales(
                    view.geometry, view.slots[layer].activations, view.capacity)) +
                    scale_offset,
                rows * scale_bytes);
        }
    }
    if (blockIdx.x == gridDim.x - 1) {
        copy_route_planes(ids, weights, view.slots[layer].ids, view.slots[layer].weights, n,
                          4 * view.geometry.routes);
    }
}

// One CTA of kStoreThreads writes rows [0, *count) of a VRAM partial into the slot's response
// payload through the HIP alias with plain stores and then publishes the response as the helper
// Op's completion signal does (startup qualification): the barrier orders every thread's stores
// before the leader's system-scope release store of *publication into the response word.
__global__ void __launch_bounds__(kStoreThreads)
    store_partial(ExpertMailboxView view, std::uint32_t layer, const void* partial,
                  const std::uint32_t* count, const std::uint64_t* publication) {
    copy_rows<kStoreThreads, kStoreBatch>(view.slots[layer].partial, partial,
                                          *count * view.geometry.result_bytes);
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(&view.slots[layer].response->word, *publication, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// One thread, after the round's helper call for `layer` in stream order: the completion signal of a
// call wider than the persistent route. The system-scope release fence writes back the device L2
// (gfx12: global_wb scope:SCOPE_SYS, then s_wait_storecnt 0), covering every earlier kernel's
// mapped payload stores, before the release store of the staged publication word. A failed or
// cancelled import staged a Failed word and a zero count, so the published payload is never
// licensed.
__global__ void publish_packet(ExpertMailboxView view, std::uint32_t layer,
                               const std::uint64_t* publication) {
    __threadfence_system();
    __hip_atomic_store(&view.slots[layer].response->word, *publication, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
}

// One thread, the HIP round graph's last node: the system-scope fence writes back the device L2
// (every earlier kernel's mapped timestamp stores included) before the round-end stamp.
__global__ void round_end(ExpertHipRoundTimes* times) {
    __threadfence_system();
    __hip_atomic_store(&times->round_end, static_cast<std::uint64_t>(wall_clock64()),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One thread. Bounded wait for a queued prefill request. Benign cancellation does not end it:
// the following DMA must not read the request while CUDA is still writing it, nor may the
// export release a reused response slot before CUDA has collected the previous ticket. The wait
// ends on its ticket, its own deadline (which poisons the round), or an aborted() round; a
// poisoned round is never recovered and its backing outlives both runtime joins, so the copies
// queued behind an aborted wait move only bytes nothing licenses, and one stalled peer costs one
// deadline per round rather than one per queued request. The relaxed polls become the ticket's
// acquire through the system fence after the match. Only a valid Work packet enables compute.
__global__ void prefill_import_packet(ExpertPrefillView view, std::uint32_t request,
                                      std::uint32_t layer, std::uint32_t tokens,
                                      std::uint32_t* count, std::uint64_t deadline_ticks) {
    const auto* header           = view.slots[request % view.ring.entries].request;
    const std::uint64_t sequence = view.control->sequence;
    const auto ticket            = expert_prefill_ticket(sequence, request);
    const auto start             = static_cast<std::uint64_t>(wall_clock64());
    bool valid                   = true;
    for (;;) {
        const auto seen  = relaxed(&header->sequence);
        const bool stop  = aborted(view, sequence);
        if (seen == ticket) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            break;
        }
        if (stop) {
            // A no-op beside a fatal record; after a host abort it names the stopped layer.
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
    if (valid && cancelled(view, sequence)) {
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

// One thread, after the response payload's DMA completed in stream order. The response ticket
// publishes the status; a cancelled packet must not depend on CUDA seeing the host's flag.
__global__ void prefill_export_packet(ExpertPrefillView view, std::uint32_t request,
                                      std::uint32_t layer, std::uint32_t tokens,
                                      const std::uint32_t* count) {
    auto* header                 = view.slots[request % view.ring.entries].response;
    const std::uint64_t sequence = view.control->sequence;
    __threadfence_system();
    // Only the import stream latches HIP faults. The response stream may observe a late
    // cancellation, but must not race the import stream's write of a fatal error.
    const auto own = failure_code(view.failure), peer = failure_code(view.peer_failure);
    const bool stop = relaxed(&view.cancellation->sequence) == sequence ||
                      own == ExpertWireError::Cancelled || peer == ExpertWireError::Cancelled;
    header->version        = kExpertWireVersion;
    header->layer          = layer;
    header->tokens         = tokens;
    header->compact_tokens = tokens;
    header->status = aborted(view, sequence) ? ExpertWireStatus::Failed
                     : stop                  ? ExpertWireStatus::Cancelled
                     : *count != tokens      ? ExpertWireStatus::Failed
                                             : ExpertWireStatus::Work;
    __threadfence_system();
    __hip_atomic_store(&header->sequence, expert_prefill_ticket(sequence, request),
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

void validate(std::uint32_t layer, std::uint32_t tokens, const ExpertMailboxView& view) {
    if (layer >= view.geometry.layers || tokens == 0 || tokens > view.capacity) {
        throw std::invalid_argument("expert HIP mailbox shape out of range");
    }
}
} // namespace

mailbox_hip::ImportWaitTicks mailbox_hip::import_wait_ticks(const ExpertMailboxView& view,
                                                            std::uint32_t layer,
                                                            std::uint32_t tokens,
                                                            const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    int device = 0, khz = 0;
    check(hipGetDevice(&device), "current device");
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device), "wall clock rate");
    if (khz <= 0) { throw HipError("expert helper has no constant wall clock"); }
    const auto ticks = [khz](std::uint64_t ns) {
        return static_cast<std::uint64_t>(khz) * (ns / 1'000'000);
    };
    return {.request = ticks(view.request_wait_ns), .seal = ticks(kExpertSealWaitNs)};
}

void expert_mailbox_hip_import(ExpertMailboxView view, std::uint32_t layer, void* x, void* scales,
                               void* ids, void* weights, std::uint32_t* count,
                               std::uint64_t* publication, std::uint32_t tokens,
                               const HipStream& stream) {
    const auto waits = mailbox_hip::import_wait_ticks(view, layer, tokens, stream);
    const auto grid = import_blocks(view.import_route, tokens);
    const auto queue = static_cast<hipStream_t>(stream.get());
    if (view.import_route == ExpertImportRoute::Mapped) {
        import_packet<ExpertImportRoute::Mapped><<<grid, kImportThreads, 0, queue>>>(
            view, layer, static_cast<std::byte*>(x), static_cast<std::byte*>(scales), ids, weights,
            count, publication, tokens, waits);
    } else {
        import_packet<ExpertImportRoute::Split48><<<grid, kImportThreads, 0, queue>>>(
            view, layer, static_cast<std::byte*>(x), static_cast<std::byte*>(scales), ids, weights,
            count, publication, tokens, waits);
    }
    check(hipGetLastError(), "import launch");
    if (expert_request_dma(view.import_route, tokens)) {
        const std::size_t columns     = tokens;
        const std::size_t route_bytes = expert_route_plane_bytes(view.geometry);
        hip_copy_to_device(x, view.slots[layer].host_activations, columns * view.geometry.activation_bytes,
                           stream);
        if (view.geometry.scale_bytes != 0) {
            hip_copy_to_device(
                scales, expert_slot_scales(view.geometry, view.slots[layer].host_activations, view.capacity),
                columns * view.geometry.scale_bytes, stream);
        }
        hip_copy_to_device(ids, view.slots[layer].host_ids, columns * route_bytes, stream);
        hip_copy_to_device(weights, view.slots[layer].host_weights, columns * route_bytes, stream);
    }
}

void expert_mailbox_hip_publish(ExpertMailboxView view, std::uint32_t layer,
                                const std::uint64_t* publication, std::uint32_t tokens,
                                const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    publish_packet<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(view, layer, publication);
    check(hipGetLastError(), "publish launch");
}

void expert_mailbox_hip_round_end(ExpertMailboxView view, const HipStream& stream) {
    stream.bind();
    round_end<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(view.hip_times);
    check(hipGetLastError(), "round-end launch");
}

void expert_mailbox_hip_store_partial(ExpertMailboxView view, std::uint32_t layer,
                                      const void* partial, const std::uint32_t* count,
                                      const std::uint64_t* publication, std::uint32_t tokens,
                                      const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    store_partial<<<1, kStoreThreads, 0, static_cast<hipStream_t>(stream.get())>>>(
        view, layer, partial, count, publication);
    check(hipGetLastError(), "partial store launch");
}

void expert_mailbox_hip_prefill_import(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       void* activations, void* scales, void* ids, void* weights,
                                       std::uint32_t* count, const HipStream& stream) {
    stream.bind();
    if (!expert_prefill_shape_valid(shape, view.geometry, view.ring.tokens)) {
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
    const auto& entry             = view.slots[shape.request % view.ring.entries];
    const std::size_t tokens      = shape.tokens;
    const std::size_t route_bytes = expert_route_plane_bytes(view.geometry);
    hip_copy_to_device(activations, entry.host_activations, tokens * shape.form.activation_bytes,
                       stream);
    if (shape.form.scale_bytes != 0) {
        hip_copy_to_device(scales, entry.host_scales, tokens * shape.form.scale_bytes, stream);
    }
    hip_copy_to_device(ids, entry.host_ids, tokens * route_bytes, stream);
    hip_copy_to_device(weights, entry.host_weights, tokens * route_bytes, stream);
}

void expert_mailbox_hip_prefill_export(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                       const void* result, const std::uint32_t* count,
                                       const HipStream& stream) {
    stream.bind();
    if (!expert_prefill_shape_valid(shape, view.geometry, view.ring.tokens)) {
        throw std::invalid_argument("expert HIP mailbox prefill shape out of range");
    }
    hip_copy_to_host(view.slots[shape.request % view.ring.entries].host_result, result,
                     std::size_t{shape.tokens} * view.geometry.result_bytes, stream);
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
