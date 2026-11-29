#include "core/expert_mailbox.cuh"
#include "core/expert_mailbox.h"

#include <chrono>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
constexpr std::uint32_t kCopyThreads = 256;
// Each acquiring CTA copies up to four BF16 [2560] response columns: 1280 uint4 units, five per
// thread, all loaded before any is stored.
constexpr std::uint32_t kAcquireColumns      = 4;
constexpr std::uint32_t kColumnUnits         = kExpertDecodeResultBytes / 16;
constexpr std::uint32_t kAcquireUnitsPerLane = kAcquireColumns * kColumnUnits / kCopyThreads;
static_assert(kExpertDecodeResultBytes % 16 == 0 && kExpertActivationBytes % 16 == 0);
static_assert(kAcquireColumns * kColumnUnits == kAcquireUnitsPerLane * kCopyThreads);

// One CTA of kCopyThreads copies `units` uint4 units: thread i owns units i + k * kCopyThreads.
// Every batch issues its kBatch loads before any of their stores, so a latency-bound source
// (mapped host memory, or VRAM feeding posted mapped stores) keeps kBatch x 4 KiB in flight per
// CTA instead of the 4 KiB of a load-store loop. The decode response uses 5120 bytes per column.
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
// compact count (40 N bytes) use scalar copies. Bases are 16-byte aligned.
__device__ void copy_bytes(void* destination, const void* source, std::uint32_t bytes) {
    copy_units<8>(static_cast<uint4*>(destination), static_cast<const uint4*>(source), bytes / 16);
    auto* tail_dst       = static_cast<std::uint32_t*>(destination);
    const auto* tail_src = static_cast<const std::uint32_t*>(source);
    for (std::uint32_t i = (bytes / 16) * 4 + threadIdx.x; i < bytes / 4; i += kCopyThreads) {
        tail_dst[i] = tail_src[i];
    }
}

// One CTA of kCopyThreads per slot, the request's single writer, for a packet of `tokens` columns
// (the captured graph's). Mapped route (tokens < kExpertMailboxDmaTokens): the leader issues the
// ingress loads at entry and uses them only at publication, so their mapped round trip overlaps
// the copy of min(N, tokens) compact rows and both route planes; HIP reads the payload only after
// it matches the publication, so no writer guard is needed. Request-DMA route: the leader reads
// the ingress line and claims the writer guard (claim_writer) before any payload store, and clears
// it after publication. Every writer's stores precede its system fence and the CTA barrier, which
// precede the leader's release store of the publication word. No payload access for SKIP.
// kHeld (qualification only) makes a writable leader spin for hold_ns of the global timer after it
// has read the ingress line and, on the request-DMA route, claimed the guard, before any payload
// store: a writer stalled mid-copy. The production instantiation has no hold.
template <bool kHeld>
__global__ void __launch_bounds__(kCopyThreads)
    publish(ExpertMailboxView view, std::uint32_t layer, const void* x, const void* ids,
            const void* weights, const std::uint32_t* count, std::uint32_t tokens,
            std::uint64_t hold_ns) {
    __shared__ bool writable;
    const bool guarded = tokens >= kExpertMailboxDmaTokens;
    expert_wire_cuda::Ingress round{};
    if (threadIdx.x == 0) {
        round    = expert_wire_cuda::ingress(view);
        writable = !guarded || expert_wire_cuda::claim_writer(view, layer, round.sequence);
        if constexpr (kHeld) {
            const std::uint64_t start = expert_wire_cuda::now_ns();
            while (writable && expert_wire_cuda::now_ns() - start < hold_ns) { __nanosleep(1000); }
        }
    }
    __syncthreads();
    if (!writable) { return; }
    const auto n    = *count;
    const auto rows = min(n, min(tokens, view.capacity));
    copy_bytes(view.slots[layer].activations, x, rows * kExpertActivationBytes);
    copy_bytes(view.slots[layer].ids, ids, rows * 40);
    copy_bytes(view.slots[layer].weights, weights, rows * 40);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    expert_wire_cuda::publish_request(view, layer, tokens, n, round);
    if (guarded) {
        expert_wire_cuda::Sequence(view.slots[layer].request->copy_guard)
            .store(0, cuda::memory_order_release);
    }
    if (view.cuda_times != nullptr) {
        view.cuda_times->cuda[static_cast<std::uint32_t>(view.ring)][layer].publish_end =
            expert_wire_cuda::now_ns();
    }
}

// Grid ceil(capacity / kAcquireColumns), block kCopyThreads: CTA b copies response columns
// [4 b, min(4 b + 4, N)) and exits without any mapped access when 4 b >= N (so N = 0 neither
// polls nor reads). Each active CTA's leader acquires the response word itself, and a shared
// flag plus barrier transfers that acquisition to its payload readers; CTA 0's leader alone
// records failures (acquire_response), the others only observe (observe_response). Consumers
// may not license any result on a latched error. With view.cuda_times, CTA 0's leader also stamps
// the packet's acquire_start at entry and acquire_end when its wait ends (both at entry for N = 0).
__global__ void __launch_bounds__(kCopyThreads)
    acquire(ExpertMailboxView view, std::uint32_t layer, const std::uint32_t* count,
            uint4* __restrict__ partial) {
    __shared__ bool valid;
    const bool timer = blockIdx.x == 0 && threadIdx.x == 0 && view.cuda_times != nullptr;
    const auto entry = timer ? expert_wire_cuda::now_ns() : 0;
    const auto n     = *count;
    const auto first = blockIdx.x * kAcquireColumns;
    if (timer && n == 0) {
        auto& times         = view.cuda_times->cuda[static_cast<std::uint32_t>(view.ring)][layer];
        times.acquire_start = entry;
        times.acquire_end   = entry;
    }
    if (first >= n) { return; }
    if (threadIdx.x == 0) {
        valid = blockIdx.x == 0 ? expert_wire_cuda::acquire_response(view, layer, n)
                                : expert_wire_cuda::observe_response(view, layer, n);
        if (timer) {
            auto& times = view.cuda_times->cuda[static_cast<std::uint32_t>(view.ring)][layer];
            times.acquire_start = entry;
            times.acquire_end   = expert_wire_cuda::now_ns();
        }
    }
    __syncthreads();
    if (!valid) { return; }
    const auto offset = first * kColumnUnits;
    copy_units<kAcquireUnitsPerLane>(partial + offset,
                                     static_cast<const uint4*>(view.slots[layer].partial) + offset,
                                     (min(n, first + kAcquireColumns) - first) * kColumnUnits);
}

// One thread each. The ticket is formed on the device: the round's control sequence lives in
// mapped memory that only the device alias of the view can dereference.
__global__ void prefill_publish(ExpertPrefillView view, std::uint32_t request, std::uint32_t layer,
                                std::uint32_t tokens) {
    expert_wire_cuda::publish_prefill_request(
        view, request % kExpertPrefillRing, layer, tokens,
        expert_prefill_ticket(view.control->sequence, request));
}

__global__ void prefill_acquire(ExpertPrefillView view, std::uint32_t request, std::uint32_t layer,
                                std::uint32_t tokens) {
    expert_wire_cuda::acquire_prefill_response(
        view, request % kExpertPrefillRing, layer, tokens,
        expert_prefill_ticket(view.control->sequence, request));
}

void checked_launch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw HipError(std::string("expert mailbox CUDA launch: ") + cudaGetErrorString(status));
    }
}

void check_layer(std::uint32_t layer) {
    if (layer >= kExpertMailboxLayers) {
        throw std::invalid_argument("expert mailbox layer exceeds 47");
    }
}

void check_prefill(const ExpertPrefillView& view, const ExpertPrefillShape& shape) {
    if (!expert_prefill_shape_valid(shape, view.capacity)) {
        throw std::invalid_argument("expert mailbox prefill request shape out of range");
    }
}

void checked_copy(cudaError_t status) {
    if (status != cudaSuccess) {
        throw HipError(std::string("expert mailbox CUDA copy: ") + cudaGetErrorString(status));
    }
}

void check_packet(const ExpertMailboxView& view, std::uint32_t layer, std::uint32_t tokens) {
    check_layer(layer);
    if (tokens == 0 || tokens > view.capacity) {
        throw std::invalid_argument("expert mailbox packet columns outside the ring's capacity");
    }
}
} // namespace

void expert_mailbox_cuda_publish(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                 const void* ids, const void* weights, const std::uint32_t* count,
                                 std::uint32_t tokens, void* stream) {
    check_packet(view, layer, tokens);
    publish<false><<<1, kCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        view, layer, x, ids, weights, count, tokens, 0);
    checked_launch();
}

void expert_mailbox_cuda_publish_held(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                      const void* ids, const void* weights,
                                      const std::uint32_t* count, std::uint32_t tokens,
                                      std::chrono::microseconds hold, void* stream) {
    check_packet(view, layer, tokens);
    if (hold.count() < 1 || hold.count() > 1'000'000) {
        throw std::invalid_argument("expert mailbox publish hold must be 1 to 1,000,000 us");
    }
    publish<true><<<1, kCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        view, layer, x, ids, weights, count, tokens,
        static_cast<std::uint64_t>(hold.count()) * 1000);
    checked_launch();
}

void expert_mailbox_cuda_acquire(ExpertMailboxView view, std::uint32_t layer,
                                 const std::uint32_t* count, void* partial, void* stream) {
    check_layer(layer);
    const auto blocks = (view.capacity + kAcquireColumns - 1) / kAcquireColumns;
    acquire<<<blocks, kCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        view, layer, count, static_cast<uint4*>(partial));
    checked_launch();
}

void expert_mailbox_cuda_prefill_publish(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         const void* activations, const void* scales,
                                         const void* ids, const void* weights, void* stream) {
    check_prefill(view, shape);
    const auto queue  = static_cast<cudaStream_t>(stream);
    const auto& entry = view.slots[shape.request % kExpertPrefillRing];
    checked_copy(cudaMemcpyAsync(entry.host_activations, activations,
                                 shape.tokens * shape.activation_row_bytes, cudaMemcpyDeviceToHost,
                                 queue));
    if (shape.row_scales) {
        checked_copy(cudaMemcpyAsync(entry.host_scales, scales,
                                     shape.tokens * kExpertPrefillScaleBytes,
                                     cudaMemcpyDeviceToHost, queue));
    }
    checked_copy(cudaMemcpyAsync(entry.host_ids, ids, shape.tokens * kExpertPrefillPlaneBytes,
                                 cudaMemcpyDeviceToHost, queue));
    checked_copy(cudaMemcpyAsync(entry.host_weights, weights,
                                 shape.tokens * kExpertPrefillPlaneBytes, cudaMemcpyDeviceToHost,
                                 queue));
    prefill_publish<<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens);
    checked_launch();
}

void expert_mailbox_cuda_prefill_acquire(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         void* result, void* stream) {
    check_prefill(view, shape);
    const auto queue = static_cast<cudaStream_t>(stream);
    prefill_acquire<<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens);
    checked_launch();
    checked_copy(cudaMemcpyAsync(result, view.slots[shape.request % kExpertPrefillRing].host_result,
                                 shape.tokens * kExpertPrefillResultBytes, cudaMemcpyHostToDevice,
                                 queue));
}
} // namespace ninfer
