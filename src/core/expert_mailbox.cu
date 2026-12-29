#include "core/expert_mailbox.cuh"
#include "core/expert_mailbox.h"

#include <chrono>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
constexpr std::uint32_t kCopyThreads      = 256;
constexpr std::uint32_t kPairedMaxColumns = 48;
constexpr std::uint32_t kFp32RowBytes     = 768 * sizeof(float);
// Each acquiring CTA copies up to four response columns of result_bytes (a multiple of 1024,
// expert_mailbox_geometry_valid): result_bytes / 1024 uint4 units per thread per batch, all loaded
// before any is stored. The acquire kernel is instantiated for the response widths of the expert
// families: FP32 [768] (3 units), BF16 [2560] (5 units) and BF16 [5120] (10 units).
constexpr std::uint32_t kAcquireColumns = 4;

constexpr std::uint32_t acquire_units_per_lane(std::uint32_t result_bytes) {
    return kAcquireColumns * (result_bytes / 16) / kCopyThreads;
}

constexpr auto kFp32UnitsPerLane = acquire_units_per_lane(kFp32RowBytes);

// One CTA of kCopyThreads copies `units` uint4 units: thread i owns units i + k * kCopyThreads.
// Every batch issues its kBatch loads before any of their stores, so a latency-bound source
// (mapped host memory, or VRAM feeding posted mapped stores) keeps kBatch x 4 KiB in flight per
// CTA instead of the 4 KiB of a load-store loop.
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

// uint4 units cover the aligned prefix; the final I32/FP32 metadata elements of an odd compact
// count (4 routes N bytes, not a multiple of 16) use scalar copies. Bases are 16-byte aligned.
__device__ void copy_bytes(void* destination, const void* source, std::uint32_t bytes) {
    copy_units<8>(static_cast<uint4*>(destination), static_cast<const uint4*>(source), bytes / 16);
    auto* tail_dst       = static_cast<std::uint32_t*>(destination);
    const auto* tail_src = static_cast<const std::uint32_t*>(source);
    for (std::uint32_t i = (bytes / 16) * 4 + threadIdx.x; i < bytes / 4; i += kCopyThreads) {
        tail_dst[i] = tail_src[i];
    }
}

// One CTA of kCopyThreads per slot, the request's single writer, for a packet of `tokens` columns
// (the captured graph's). For a mapped packet the leader issues the
// ingress loads at entry and uses them only at publication, so their mapped round trip overlaps
// the copy of min(N, tokens) compact activation rows, their scale rows (geometries with a scale
// plane) and both route planes; HIP reads the payload only after
// it matches the publication, so no writer guard is needed. Request-DMA route: the leader reads
// the ingress line and claims the writer guard (claim_writer) before any payload store, and clears
// it after publication. Every writer's stores precede its system fence and the CTA barrier, which
// precede the leader's release store of the publication word. No payload access for SKIP.
// kHeld (qualification only) makes a writable leader spin for hold_ns of the global timer after it
// has read the ingress line and, on the request-DMA route, claimed the guard, before any payload
// store: a writer stalled mid-copy. The production instantiation has no hold.
template <bool kHeld>
__global__ void __launch_bounds__(kCopyThreads)
    publish(ExpertMailboxView view, std::uint32_t layer, const void* x, const void* scales,
            const void* ids, const void* weights, const std::uint32_t* count, std::uint32_t tokens,
            std::uint64_t hold_ns) {
    __shared__ bool writable;
    const bool guarded = expert_request_dma(view.import_route, tokens);
    const auto slot    = expert_wire_cuda::decode_slot(view, layer);
    expert_wire_cuda::Ingress round{};
    if (threadIdx.x == 0) {
        round    = expert_wire_cuda::ingress(view);
        writable = !guarded || expert_wire_cuda::claim_writer(slot, round.sequence);
        if constexpr (kHeld) {
            const std::uint64_t start = expert_wire_cuda::now_ns();
            while (writable && expert_wire_cuda::now_ns() - start < hold_ns) { __nanosleep(1000); }
        }
    }
    __syncthreads();
    auto* const times = threadIdx.x == 0 && view.cuda_times != nullptr
                            ? &view.cuda_times->cuda[static_cast<std::uint32_t>(view.ring)][layer]
                            : nullptr;
    if (!writable) {
        if (times != nullptr) { times->publish_end = 0; }
        return;
    }
    const auto n           = *count;
    const auto rows        = min(n, min(tokens, view.capacity));
    const auto route_bytes = 4 * view.geometry.routes;
    copy_bytes(view.slots[layer].activations, x, rows * view.geometry.activation_bytes);
    if (view.geometry.scale_bytes != 0) {
        copy_bytes(expert_slot_scales(view.geometry, view.slots[layer].activations, view.capacity),
                   scales, rows * view.geometry.scale_bytes);
    }
    copy_bytes(view.slots[layer].ids, ids, rows * route_bytes);
    copy_bytes(view.slots[layer].weights, weights, rows * route_bytes);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) { return; }
    if (view.cuda_receive_state != nullptr) { view.cuda_receive_state[layer] = {}; }
    expert_wire_cuda::publish_request(slot, layer, tokens, n, round);
    if (guarded) {
        expert_wire_cuda::Sequence(view.slots[layer].request->copy_guard)
            .store(0, cuda::memory_order_release);
    }
    if (times != nullptr) { times->publish_end = expert_wire_cuda::now_ns(); }
}

constexpr std::uint32_t kGatherBytes    = 1536;
constexpr std::uint32_t kGatherLanes    = 32;
constexpr std::uint32_t kGatherRowUnits = kGatherBytes / sizeof(uint4);
static_assert(kGatherRowUnits == 3 * kGatherLanes);

struct PairedPublishOperands {
    struct Packet {
        expert_wire_cuda::DecodeSlot slot;
        void* activations;
        void* ids;
        void* weights;
        ExpertCudaRoundTimes* times;
        ExpertCudaReceiveState* receive_state;
        const std::int32_t* source;
        const std::uint32_t* count;
        const void* compact_ids;
        const void* compact_weights;
        std::uint32_t route_bytes;
    };

    Packet packets[2];
};

// Two independent CTAs of 256 threads, one per mapped slot (T <= 48, no scale plane).
// The first T lanes validate source indices; a CTA vote also joins the leader's ingress/header
// check before any gather. Each warp copies one 16-byte-aligned activation row at a time;
// metadata is a flat byte copy across the CTA. Each writer system-fences before a second
// barrier hands publication to the leader. There is no cross-CTA or cross-mailbox ordering.
__global__ void __launch_bounds__(kCopyThreads)
    publish_paired(PairedPublishOperands operands, std::uint32_t layer, const uint4* x,
                   std::uint32_t tokens) {
    const auto p = operands.packets[blockIdx.x];
    const auto n = *p.count;
    expert_wire_cuda::Ingress round{};
    bool valid = n <= tokens;
    if (threadIdx.x == 0) {
        round = expert_wire_cuda::ingress(p.slot);
        valid =
            valid && expert_packet_tokens(p.slot.ring, round.tokens, round.first_tokens) == tokens;
    }
    if (n <= tokens && threadIdx.x < n) {
        valid = valid && static_cast<std::uint32_t>(p.source[threadIdx.x]) < tokens;
    }
    const bool copy = __syncthreads_and(valid) != 0;
    if (copy && n != 0) {
        const auto lane = threadIdx.x % kGatherLanes;
        for (auto row = threadIdx.x / kGatherLanes; row < n; row += kCopyThreads / kGatherLanes) {
            const auto from = static_cast<std::uint32_t>(p.source[row]) * kGatherRowUnits + lane;
            const auto to   = row * kGatherRowUnits + lane;
            const uint4 a   = x[from];
            const uint4 b   = x[from + kGatherLanes];
            const uint4 c   = x[from + 2 * kGatherLanes];
            auto* const dst = static_cast<uint4*>(p.activations);
            dst[to]         = a;
            dst[to + kGatherLanes]     = b;
            dst[to + 2 * kGatherLanes] = c;
        }
        copy_bytes(p.ids, p.compact_ids, n * p.route_bytes);
        copy_bytes(p.weights, p.compact_weights, n * p.route_bytes);
        __threadfence_system();
        __syncthreads();
    }
    if (threadIdx.x != 0) { return; }
    // An invalid inverse prefix has the same wire failure as an invalid compact count.
    if (p.receive_state != nullptr) { p.receive_state[layer] = {}; }
    expert_wire_cuda::publish_request(p.slot, layer, tokens, copy ? n : tokens + 1, round);
    if (p.times != nullptr) { p.times->cuda[0][layer].publish_end = expert_wire_cuda::now_ns(); }
}

struct ReceivePacket {
    expert_wire_cuda::DecodeSlot slot;
    ExpertCudaPacketTimes* times;
    const std::uint32_t* count;
    const uint4* mapped_partial;
    uint4* partial;
    ExpertCudaReceiveState* state;
};

constexpr auto kPairedHardWaitNs = kExpertRequestWaitNs + kExpertDecodeRoundMarginNs;

template <class T>
using ReceiveAtomic = cuda::atomic_ref<T, cuda::thread_scope_device>;

// A nonzero tile only touches the verdict on expiry. If expiry wins before tile zero acquires,
// a late reply cannot license a panel with a missing tile. If tile zero acquired first, its
// release and the expiring tile's acquire license that tile's reads. Only tile zero records
// failure.
__device__ bool wait_paired(const ReceivePacket& p, const ReceivePacket& first_packet,
                            std::uint32_t layer, std::uint32_t count, std::uint64_t entry,
                            std::uint64_t hard_wait_ns, std::uint64_t& exposed_wait_ns) {
    using namespace expert_wire_cuda;
    using Verdict         = ExpertCudaReceiveState::Verdict;
    const bool first_tile = blockIdx.x == 0;
    const bool second     = blockIdx.y == 1;
    const bool first_skip = second && *first_packet.count == 0;
    auto result           = poll_response(
        p.slot, layer, count,
        [&] {
            const auto now = now_ns();
            if (now - entry >= hard_wait_ns) { return true; }
            if (!second && !first_tile) { return false; }
            // The second allowance starts at completion of the first panel, not its reply
            // acquire. SKIP needs no copy and must not depend on any first-plane CTA running.
            const auto origin = second && !first_skip
                                    ? ReceiveAtomic(first_packet.state->panel_done_ns)
                                          .load(cuda::memory_order_relaxed)
                                    : entry;
            return origin != 0 && now >= origin && now - origin >= kExpertResponseWaitNs;
        },
        [&](bool first_probe) {
            const auto elapsed = now_ns() - entry;
            const bool in_time = elapsed < hard_wait_ns;
            if (first_tile && p.times != nullptr && (!first_probe || !in_time)) {
                exposed_wait_ns = in_time ? elapsed : hard_wait_ns;
            }
            return in_time;
        });
    ReceiveAtomic state(p.state->verdict);
    if (result == ResponseWait::Expired) {
        auto pending = Verdict::Pending;
        const bool latched =
            state.compare_exchange_strong(pending, Verdict::Expired, cuda::memory_order_acq_rel);
        // A nonzero tile can still use an on-time acquire that already licensed the panel.
        if (!first_tile) { return !latched && pending == Verdict::Ready; }
    } else if (first_tile && result == ResponseWait::Published) {
        auto pending = Verdict::Pending;
        if (!state.compare_exchange_strong(pending, Verdict::Ready, cuda::memory_order_acq_rel)) {
            result = ResponseWait::Expired;
        }
    }
    return first_tile ? record_response(p.slot, layer, result) : result == ResponseWait::Published;
}

// In both grids, CTA x covers [4x, min(4x + 4, N)) with 256 threads. Planes have 16-byte-aligned
// bases and row strides. The leader acquires its response and broadcasts through one shared bool
// and CTA barrier before any uint4 copy. Tile zero alone records errors and optional timestamps.
// Empty or out-of-range tiles skip the barrier and do not read the mapped response or payload.
template <std::uint32_t kUnitsPerLane, bool kPaired>
__device__ void acquire_tile(const ReceivePacket& p, std::uint32_t layer, std::uint32_t width,
                             bool& valid, const ReceivePacket* first_packet = nullptr,
                             std::uint64_t hard_wait_ns   = kPairedHardWaitNs,
                             std::uint64_t probe_entry_ns = 0) {
    constexpr std::uint32_t kColumnUnits = kUnitsPerLane * kCopyThreads / kAcquireColumns;
    const bool leader                    = threadIdx.x == 0;
    const bool first_tile                = blockIdx.x == 0;
    const bool timer                     = first_tile && leader && p.times != nullptr;
    // The Main stream orders poll entry after local-partial readiness. Measure from the poll,
    // not launch or publication, so a late CTA's scheduling time cannot inflate the sample.
    const auto entry     = probe_entry_ns != 0            ? probe_entry_ns
                           : leader && (kPaired || timer) ? expert_wire_cuda::now_ns()
                                                          : 0;
    const auto n         = *p.count;
    const auto first     = blockIdx.x * kAcquireColumns;
    const bool oversized = kPaired && n > width;
    if (oversized || first >= n) {
        if (oversized && first_tile && leader) {
            expert_wire_cuda::fail(p.slot, layer, ExpertWireError::Protocol);
        }
        if (timer) {
            p.times->acquire_start = entry;
            p.times->acquire_end   = entry;
            if constexpr (kPaired) { p.times->exposed_wait_ns = 0; }
        }
        return;
    }
    if (leader) {
        using namespace expert_wire_cuda;
        if constexpr (kPaired) {
            std::uint64_t exposed_wait_ns = 0;
            valid = wait_paired(p, *first_packet, layer, n, entry, hard_wait_ns, exposed_wait_ns);
            if (timer) { p.times->exposed_wait_ns = exposed_wait_ns; }
        } else {
            valid = first_tile
                        ? record_response(p.slot, layer,
                                          wait_response(p.slot, layer, n, kExpertResponseWaitNs))
                        : observe_response(p.slot, layer, n);
        }
        if (timer) {
            p.times->acquire_start = entry;
            p.times->acquire_end   = now_ns();
        }
    }
    __syncthreads();
    if (!valid) { return; }
    const auto offset = first * kColumnUnits;
    copy_units<kUnitsPerLane>(p.partial + offset, p.mapped_partial + offset,
                              (min(n, first + kAcquireColumns) - first) * kColumnUnits);
    if constexpr (kPaired) {
        if (blockIdx.y == 0) {
            __syncthreads();
            const auto tiles = (n + kAcquireColumns - 1) / kAcquireColumns;
            // Join the completed stores of all active tiles before stamping panel completion.
            if (leader &&
                ReceiveAtomic(p.state->completed_tiles).fetch_add(1, cuda::memory_order_acq_rel) ==
                    tiles - 1) {
                ReceiveAtomic(p.state->panel_done_ns)
                    .store(expert_wire_cuda::now_ns(), cuda::memory_order_relaxed);
            }
        }
    }
}

// Ordered receive: grid ceil(capacity / 4), one mailbox.
template <std::uint32_t kUnitsPerLane>
__global__ void __launch_bounds__(kCopyThreads) acquire(ReceivePacket packet, std::uint32_t layer) {
    __shared__ bool valid;
    acquire_tile<kUnitsPerLane, false>(packet, layer, packet.slot.capacity, valid);
}

struct PairedReceiveOperands {
    ReceivePacket packets[2];
};

// One grid (ceil(W / 4), 2). Grid y selects a mailbox and disjoint FP32 [768, W] destination;
// grid x and shared memory follow acquire_tile. Both publishes and the local partial precede
// entry. CTAs synchronize through the verdict word, and helper 0's last copy sets helper 1's
// soft deadline. No CTA waits for another CTA to run; Main's kernel completion joins the panels.
// The qualification instantiation can delay helper 0's tile zero around poll entry and shorten
// independent waits.
template <bool kProbe>
__global__ void __launch_bounds__(kCopyThreads)
    acquire_paired(PairedReceiveOperands operands, std::uint32_t layer, std::uint32_t width,
                   std::uint64_t hold_ns, std::uint64_t hard_wait_ns,
                   ExpertPairedReceiveProbe::HoldPoint hold_point) {
    std::uint64_t probe_entry_ns = 0;
    if constexpr (kProbe) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
            const auto start = expert_wire_cuda::now_ns();
            if (hold_point == ExpertPairedReceiveProbe::HoldPoint::AfterEntry) {
                probe_entry_ns = start;
            }
            while (expert_wire_cuda::now_ns() - start < hold_ns) { __nanosleep(1000); }
        }
    }
    __shared__ bool valid;
    acquire_tile<kFp32UnitsPerLane, true>(
        operands.packets[blockIdx.y], layer, width, valid, operands.packets,
        kProbe ? hard_wait_ns : kPairedHardWaitNs, probe_entry_ns);
}

ReceivePacket receive_packet(const ExpertMailboxView& view, std::uint32_t layer,
                             const std::uint32_t* count, void* partial) {
    return {expert_wire_cuda::decode_slot(view, layer),
            view.cuda_times == nullptr
                ? nullptr
                : &view.cuda_times->cuda[static_cast<std::uint32_t>(view.ring)][layer],
            count,
            static_cast<const uint4*>(view.slots[layer].partial),
            static_cast<uint4*>(partial),
            view.cuda_receive_state == nullptr ? nullptr : view.cuda_receive_state + layer};
}

// One thread each. The ticket is formed on the device: the round's control sequence lives in
// mapped memory that only the device alias of the view can dereference.
__global__ void prefill_publish(ExpertPrefillView view, std::uint32_t request, std::uint32_t layer,
                                std::uint32_t tokens) {
    expert_wire_cuda::publish_prefill_request(
        view, request % view.ring.entries, layer, tokens,
        expert_prefill_ticket(view.control->sequence, request));
}

template <bool Measure, bool Capture = false>
__global__ void prefill_acquire(ExpertPrefillView view, std::uint32_t request, std::uint32_t layer,
                                std::uint32_t tokens, std::uint64_t* wait_ns,
                                ExpertPrefillCapture capture = {}) {
    const auto entry = request % view.ring.entries;
    __shared__ bool work;
    if (threadIdx.x == 0) {
        const auto start    = Measure ? expert_wire_cuda::now_ns() : 0;
        const bool acquired = expert_wire_cuda::acquire_prefill_response(
            view, entry, layer, tokens, expert_prefill_ticket(view.control->sequence, request));
        if constexpr (Measure) { *wait_ns = expert_wire_cuda::now_ns() - start; }
        if constexpr (Capture) {
            work = acquired;
            if (acquired) {
                capture.headers->request  = *view.slots[entry].request;
                capture.headers->response = *view.slots[entry].response;
            } else {
                capture.headers->response.sequence = 0;
            }
        }
    }
    if constexpr (Capture) {
        // One CTA snapshots the acquired request before this stream can publish into its slot
        // again. Thread zero acquires the response and the barrier licenses the CTA's reads.
        __syncthreads();
        if (!work) { return; }
        const auto* ids = static_cast<const std::int32_t*>(view.slots[entry].ids);
        for (std::uint32_t i = threadIdx.x; i < tokens * view.geometry.routes; i += blockDim.x) {
            capture.ids[i] = ids[i];
        }
    }
}

void checked_launch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw HipError(std::string("expert mailbox CUDA launch: ") + cudaGetErrorString(status));
    }
}

void check_layer(const ExpertMailboxView& view, std::uint32_t layer) {
    if (layer >= view.geometry.layers) {
        throw std::invalid_argument("expert mailbox layer outside the geometry's layers");
    }
}

void check_prefill(const ExpertPrefillView& view, const ExpertPrefillShape& shape) {
    if (!expert_prefill_shape_valid(shape, view.geometry, view.ring.tokens)) {
        throw std::invalid_argument("expert mailbox prefill request shape out of range");
    }
}

void checked_copy(cudaError_t status) {
    if (status != cudaSuccess) {
        throw HipError(std::string("expert mailbox CUDA copy: ") + cudaGetErrorString(status));
    }
}

void check_packet(const ExpertMailboxView& view, std::uint32_t layer, std::uint32_t tokens) {
    check_layer(view, layer);
    if (tokens == 0 || tokens > view.capacity) {
        throw std::invalid_argument("expert mailbox packet columns outside the ring's capacity");
    }
}
} // namespace

void expert_mailbox_cuda_publish(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                 const void* scales, const void* ids, const void* weights,
                                 const std::uint32_t* count, std::uint32_t tokens, void* stream) {
    check_packet(view, layer, tokens);
    publish<false><<<1, kCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        view, layer, x, scales, ids, weights, count, tokens, 0);
    checked_launch();
}

void expert_mailbox_cuda_publish_paired(const ExpertMappedGather (&packets)[2], std::uint32_t layer,
                                        const void* x, std::uint32_t tokens, void* stream) {
    const auto aligned = [](const void* ptr, std::size_t bytes) {
        return ptr != nullptr && reinterpret_cast<std::uintptr_t>(ptr) % bytes == 0;
    };
    if (tokens > kPairedMaxColumns || !aligned(x, alignof(uint4))) {
        throw std::invalid_argument(
            "expert mailbox paired publish: invalid width or activation plane");
    }
    PairedPublishOperands operands{};
    for (std::size_t h = 0; h < 2; ++h) {
        const auto& p = packets[h];
        if (p.view == nullptr || p.view->import_route != ExpertImportRoute::Mapped ||
            p.view->ring != ExpertDecodeRing::Primary || p.view->geometry.scale_bytes != 0 ||
            p.view->geometry.activation_bytes != kGatherBytes) {
            throw std::invalid_argument(
                "expert mailbox paired publish: requires mapped primary ring with 1536-byte rows");
        }
        const auto& view = *p.view;
        check_packet(view, layer, tokens);
        if (!aligned(p.source, alignof(uint4)) || !aligned(p.count, alignof(std::uint32_t)) ||
            !aligned(p.ids, alignof(uint4)) || !aligned(p.weights, alignof(uint4))) {
            throw std::invalid_argument("expert mailbox paired publish: invalid compact planes");
        }
        const auto& slot    = view.slots[layer];
        operands.packets[h] = {expert_wire_cuda::decode_slot(view, layer),
                               slot.activations,
                               slot.ids,
                               slot.weights,
                               view.cuda_times,
                               view.cuda_receive_state,
                               p.source,
                               p.count,
                               p.ids,
                               p.weights,
                               4 * view.geometry.routes};
    }
    if (operands.packets[0].slot.request == operands.packets[1].slot.request) {
        throw std::invalid_argument(
            "expert mailbox paired publish: two distinct destination slots required");
    }
    publish_paired<<<2, kCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        operands, layer, static_cast<const uint4*>(x), tokens);
    checked_launch();
}

void expert_mailbox_cuda_publish_held(ExpertMailboxView view, std::uint32_t layer, const void* x,
                                      const void* scales, const void* ids, const void* weights,
                                      const std::uint32_t* count, std::uint32_t tokens,
                                      std::chrono::microseconds hold, void* stream) {
    check_packet(view, layer, tokens);
    if (hold.count() < 1 || hold.count() > 1'000'000) {
        throw std::invalid_argument("expert mailbox publish hold must be 1 to 1,000,000 us");
    }
    publish<true><<<1, kCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        view, layer, x, scales, ids, weights, count, tokens,
        static_cast<std::uint64_t>(hold.count()) * 1000);
    checked_launch();
}

void expert_mailbox_cuda_acquire(ExpertMailboxView view, std::uint32_t layer,
                                 const std::uint32_t* count, void* partial, void* stream) {
    check_layer(view, layer);
    const auto blocks = (view.capacity + kAcquireColumns - 1) / kAcquireColumns;
    const auto queue  = static_cast<cudaStream_t>(stream);
    const auto packet = receive_packet(view, layer, count, partial);
    switch (acquire_units_per_lane(view.geometry.result_bytes)) {
    case 3:
        acquire<3><<<blocks, kCopyThreads, 0, queue>>>(packet, layer);
        break;
    case 5:
        acquire<5><<<blocks, kCopyThreads, 0, queue>>>(packet, layer);
        break;
    case 10:
        acquire<10><<<blocks, kCopyThreads, 0, queue>>>(packet, layer);
        break;
    default:
        throw std::invalid_argument("expert mailbox acquire: no kernel for this response width");
    }
    checked_launch();
}

void expert_mailbox_cuda_acquire_paired(const ExpertMappedReceive (&packets)[2],
                                        std::uint32_t layer, std::uint32_t tokens, void* stream,
                                        ExpertPairedReceiveProbe probe) {
    const auto aligned = [](const void* ptr, std::size_t bytes) {
        return ptr != nullptr && reinterpret_cast<std::uintptr_t>(ptr) % bytes == 0;
    };
    if (tokens == 0 || tokens > kPairedMaxColumns) {
        throw std::invalid_argument("expert mailbox paired acquire: width must be 1 to 48");
    }
    PairedReceiveOperands operands{};
    for (std::size_t h = 0; h < 2; ++h) {
        const auto& p = packets[h];
        if (p.view == nullptr || p.view->import_route != ExpertImportRoute::Mapped ||
            p.view->ring != ExpertDecodeRing::Primary ||
            p.view->geometry.activation_bytes != kGatherBytes ||
            p.view->geometry.scale_bytes != 0 || p.view->geometry.result_bytes != kFp32RowBytes) {
            throw std::invalid_argument(
                "expert mailbox paired acquire: requires mapped FP32 primary rings");
        }
        check_packet(*p.view, layer, tokens);
        if (!aligned(p.count, alignof(std::uint32_t)) || !aligned(p.partial, alignof(uint4)) ||
            !aligned(p.view->slots[layer].partial, alignof(uint4)) ||
            !aligned(p.view->cuda_receive_state, alignof(ExpertCudaReceiveState))) {
            throw std::invalid_argument("expert mailbox paired acquire: invalid device planes");
        }
        operands.packets[h] = receive_packet(*p.view, layer, p.count, p.partial);
    }
    const auto a = reinterpret_cast<std::uintptr_t>(packets[0].partial);
    const auto b = reinterpret_cast<std::uintptr_t>(packets[1].partial);
    if ((a < b ? b - a : a - b) < std::size_t{tokens} * kFp32RowBytes ||
        operands.packets[0].slot.failure == operands.packets[1].slot.failure ||
        operands.packets[0].state == operands.packets[1].state) {
        throw std::invalid_argument(
            "expert mailbox paired acquire: requires disjoint destinations and mailboxes");
    }
    const dim3 grid((tokens + kAcquireColumns - 1) / kAcquireColumns, 2);
    const auto queue = static_cast<cudaStream_t>(stream);
    if (probe.hold_tile_zero.count() == 0 && probe.hard_wait.count() == 0) {
        acquire_paired<false><<<grid, kCopyThreads, 0, queue>>>(operands, layer, tokens, 0, 0, {});
    } else {
        using namespace std::chrono;
        if (probe.hold_tile_zero < milliseconds::zero() || probe.hold_tile_zero > seconds(1) ||
            probe.hard_wait < milliseconds::zero() || probe.hard_wait > seconds(1)) {
            throw std::invalid_argument("expert mailbox paired acquire: invalid probe duration");
        }
        const auto hold_ns =
            static_cast<std::uint64_t>(duration_cast<nanoseconds>(probe.hold_tile_zero).count());
        const auto hard_ns =
            probe.hard_wait.count() == 0
                ? kPairedHardWaitNs
                : static_cast<std::uint64_t>(duration_cast<nanoseconds>(probe.hard_wait).count());
        acquire_paired<true><<<grid, kCopyThreads, 0, queue>>>(operands, layer, tokens, hold_ns,
                                                               hard_ns, probe.hold_point);
    }
    checked_launch();
}

void expert_mailbox_cuda_prefill_publish(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         const void* activations, const void* scales,
                                         const void* ids, const void* weights, void* stream) {
    check_prefill(view, shape);
    const auto queue              = static_cast<cudaStream_t>(stream);
    const auto& entry             = view.slots[shape.request % view.ring.entries];
    const std::size_t tokens      = shape.tokens;
    const std::size_t route_bytes = expert_route_plane_bytes(view.geometry);
    checked_copy(cudaMemcpyAsync(entry.host_activations, activations,
                                 tokens * shape.form.activation_bytes, cudaMemcpyDeviceToHost,
                                 queue));
    if (shape.form.scale_bytes != 0) {
        checked_copy(cudaMemcpyAsync(entry.host_scales, scales, tokens * shape.form.scale_bytes,
                                     cudaMemcpyDeviceToHost, queue));
    }
    checked_copy(
        cudaMemcpyAsync(entry.host_ids, ids, tokens * route_bytes, cudaMemcpyDeviceToHost, queue));
    checked_copy(cudaMemcpyAsync(entry.host_weights, weights, tokens * route_bytes,
                                 cudaMemcpyDeviceToHost, queue));
    prefill_publish<<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens);
    checked_launch();
}

void expert_mailbox_cuda_prefill_acquire(ExpertPrefillView view, const ExpertPrefillShape& shape,
                                         void* result, void* stream, std::uint64_t* wait_ns,
                                         ExpertPrefillCapture capture) {
    check_prefill(view, shape);
    const auto queue = static_cast<cudaStream_t>(stream);
    if (capture.headers != nullptr) {
        if (wait_ns != nullptr) {
            prefill_acquire<true, true><<<1, kCopyThreads, 0, queue>>>(
                view, shape.request, shape.layer, shape.tokens, wait_ns, capture);
        } else {
            prefill_acquire<false, true><<<1, kCopyThreads, 0, queue>>>(
                view, shape.request, shape.layer, shape.tokens, nullptr, capture);
        }
    } else if (wait_ns != nullptr) {
        prefill_acquire<true>
            <<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens, wait_ns);
    } else {
        prefill_acquire<false>
            <<<1, 1, 0, queue>>>(view, shape.request, shape.layer, shape.tokens, nullptr);
    }
    checked_launch();
    checked_copy(cudaMemcpyAsync(result, view.slots[shape.request % view.ring.entries].host_result,
                                 std::size_t{shape.tokens} * view.geometry.result_bytes,
                                 cudaMemcpyHostToDevice, queue));
}
} // namespace ninfer
