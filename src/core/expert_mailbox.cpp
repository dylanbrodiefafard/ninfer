#include "core/expert_mailbox.h"

#include <cuda_runtime_api.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer {
namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw HipError(std::string("expert helper CUDA mailbox: ") + operation + ": " +
                       cudaGetErrorString(status));
    }
}

void check_failure(const ExpertWireFailure& error) {
    if (error.code != ExpertWireError::None) {
        throw HipError(
            "expert mailbox failure code=" + std::to_string(static_cast<unsigned>(error.code)) +
            " sequence=" + std::to_string(error.sequence) +
            " layer=" + std::to_string(error.layer) +
            " ring=" + std::to_string(static_cast<unsigned>(error.ring)) +
            " side=" + std::to_string(static_cast<unsigned>(error.side)));
    }
}

std::size_t align128(std::size_t n) { return (n + 127) / 128 * 128; }

// A decode slot: its two headers, then the activation, scale, id, weight and response planes for
// `capacity` columns, each 128-byte aligned on its own (IDs and weights of an odd N need not end
// at a 16-byte unit). The activation plane is a multiple of 128 bytes, so the scale plane starts
// where expert_slot_scales puts it.
struct SlotOffsets {
    std::size_t ids, weights, partial, end;
};

SlotOffsets slot_offsets(const ExpertMailboxGeometry& geometry, std::uint32_t capacity) {
    const std::size_t columns = capacity;
    const std::size_t route   = expert_route_plane_bytes(geometry);
    SlotOffsets offsets{};
    offsets.ids =
        256 + columns * geometry.activation_bytes + align128(columns * geometry.scale_bytes);
    offsets.weights = offsets.ids + align128(columns * route);
    offsets.partial = offsets.weights + align128(columns * route);
    offsets.end     = offsets.partial + align128(columns * geometry.result_bytes);
    return offsets;
}

std::size_t stride(const ExpertMailboxGeometry& geometry, std::uint32_t capacity) {
    return slot_offsets(geometry, capacity).end;
}

std::size_t ring_index(ExpertDecodeRing ring, std::uint32_t split_capacity) {
    if (ring == ExpertDecodeRing::Split && split_capacity == 0) {
        throw std::logic_error("expert mailbox has no split ring");
    }
    return static_cast<std::size_t>(ring);
}

// Prefill ring entry: request and response headers, then the activation, scale, id, weight and
// result planes in this order, each 128-byte aligned. The activation plane holds the geometry's
// widest form and the scale plane the A8 form's scales, if it has one.
std::array<std::size_t, 5> prefill_plane_bytes(const ExpertMailboxGeometry& geometry) {
    const std::uint32_t a16 = geometry.prefill_a16 ? geometry.activation_bytes : 0;
    return {std::max(a16, geometry.prefill_a8.activation_bytes), geometry.prefill_a8.scale_bytes,
            expert_route_plane_bytes(geometry), expert_route_plane_bytes(geometry),
            geometry.result_bytes};
}

// Offsets of the planes of an entry from its first plane, and the entry's total plane bytes.
std::array<std::size_t, 6> prefill_plane_offsets(const ExpertMailboxGeometry& geometry,
                                                 std::uint32_t capacity) {
    const auto plane_bytes = prefill_plane_bytes(geometry);
    std::array<std::size_t, 6> offsets{};
    for (std::size_t i = 0; i < plane_bytes.size(); ++i) {
        offsets[i + 1] = offsets[i] + align128(std::size_t{capacity} * plane_bytes[i]);
    }
    return offsets;
}

std::size_t prefill_stride(const ExpertMailboxGeometry& geometry, std::uint32_t capacity) {
    return 256 + prefill_plane_offsets(geometry, capacity).back();
}

// Lines, then the primary ring's slots (one per geometry layer), then the split ring's (none when
// split is 0).
std::size_t ring_bytes(const ExpertMailboxGeometry& geometry, std::uint32_t capacity) {
    return capacity == 0 ? 0 : geometry.layers * stride(geometry, capacity);
}

std::size_t decode_bytes(const ExpertMailboxGeometry& geometry, std::uint32_t capacity,
                         std::uint32_t split) {
    return 512 + ring_bytes(geometry, capacity) + ring_bytes(geometry, split);
}

// The round timestamps follow the decode rings and the prefill ring; every region is a multiple
// of 128 bytes.
std::size_t times_offset(const ExpertMailboxGeometry& geometry, std::uint32_t capacity,
                         std::uint32_t split, const ExpertPrefillRing& prefill) {
    return decode_bytes(geometry, capacity, split) +
           prefill.entries * prefill_stride(geometry, prefill.tokens);
}

ExpertPrefillView prefill_view_at(void* base, const ExpertMailboxGeometry& geometry,
                                  std::size_t decode, const ExpertPrefillRing& prefill) {
    auto* p = static_cast<std::byte*>(base);
    ExpertPrefillView result{};
    result.control      = reinterpret_cast<ExpertWireControl*>(p);
    result.cancellation = reinterpret_cast<ExpertWireCancellation*>(p + 128);
    result.failure      = reinterpret_cast<ExpertWireFailure*>(p + 256);
    result.peer_failure = reinterpret_cast<ExpertWireFailure*>(p + 384);
    result.geometry     = geometry;
    result.ring         = prefill;
    const auto offsets  = prefill_plane_offsets(geometry, prefill.tokens);
    for (std::uint32_t i = 0; i < prefill.entries; ++i) {
        auto* entry     = p + decode + i * prefill_stride(geometry, prefill.tokens);
        auto* planes    = entry + 256;
        result.slots[i] = {.request     = reinterpret_cast<ExpertWireHeader*>(entry),
                           .response    = reinterpret_cast<ExpertWireHeader*>(entry + 128),
                           .activations = planes + offsets[0],
                           .scales      = planes + offsets[1],
                           .ids         = planes + offsets[2],
                           .weights     = planes + offsets[3],
                           .result      = planes + offsets[4]};
    }
    return result;
}

// The view of `ring` in a mailbox whose primary ring has `capacity` columns per slot, whose
// split ring has `split` (the split ring's view needs a nonzero `split`) and whose prefill ring is
// `prefill`.
ExpertMailboxView view_at(void* base, const ExpertMailboxGeometry& geometry, std::uint32_t capacity,
                          std::uint32_t split, const ExpertPrefillRing& prefill,
                          ExpertDecodeRing ring) {
    auto* p = static_cast<std::byte*>(base);
    ExpertMailboxView result{};
    result.cuda_times = nullptr;
    result.hip_times  = reinterpret_cast<ExpertHipRoundTimes*>(
        p + times_offset(geometry, capacity, split, prefill));
    result.control            = reinterpret_cast<ExpertWireControl*>(p);
    result.cancellation       = reinterpret_cast<ExpertWireCancellation*>(p + 128);
    result.failure            = reinterpret_cast<ExpertWireFailure*>(p + 256);
    result.peer_failure       = reinterpret_cast<ExpertWireFailure*>(p + 384);
    result.ring               = ring;
    result.geometry           = geometry;
    const bool primary        = ring == ExpertDecodeRing::Primary;
    const auto columns        = primary ? capacity : split;
    result.capacity           = columns;
    auto* const first         = p + 512 + (primary ? 0 : ring_bytes(geometry, capacity));
    const SlotOffsets offsets = slot_offsets(geometry, columns);
    for (std::uint32_t i = 0; i < geometry.layers; ++i) {
        auto* slot      = first + i * offsets.end;
        result.slots[i] = {
            .request     = reinterpret_cast<ExpertDecodeHeader*>(slot),
            .response    = reinterpret_cast<ExpertDecodeHeader*>(slot + 128),
            .activations = slot + 256,
            .ids         = slot + offsets.ids,
            .weights     = slot + offsets.weights,
            .partial     = slot + offsets.partial,
        };
    }
    return result;
}

// The mailbox's backing: private anonymous memory that CUDA pins and maps. KFD maps the range
// without a pin of its own and stops every queue of the process whenever the kernel unmaps one of
// its pages. The kernel leaves pinned pages mapped only when they are private anonymous memory:
// compaction and reclaim skip those before they unmap them, while pinned shared memory, which is
// what cudaHostAlloc returns, is unmapped first and found pinned afterwards.
class CudaPinnedMemory {
public:
    explicit CudaPinnedMemory(std::size_t bytes) : bytes_(bytes) {
        void* const range =
            mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (range == MAP_FAILED) { fail_mapping("map"); }
        host_ = range;
        try {
            // A fork would write-protect the pages for copy-on-write, which also stops the queues.
            if (madvise(host_, bytes_, MADV_DONTFORK) != 0) { fail_mapping("exclude from fork"); }
            // Pinning for writes faults in every page; anonymous pages start zeroed.
            check(
                cudaHostRegister(host_, bytes_, cudaHostRegisterMapped | cudaHostRegisterPortable),
                "pin");
        } catch (...) {
            unmap();
            throw;
        }
    }

    ~CudaPinnedMemory() {
        const auto status = cudaHostUnregister(host_);
        if (status != cudaSuccess) {
            // A poisoned CUDA context may reject the release. Keep the backing until process
            // exit rather than terminate while propagating the original typed runtime failure.
            std::fprintf(stderr, "expert mailbox release: %s\n", cudaGetErrorString(status));
            return;
        }
        unmap();
    }

    CudaPinnedMemory(const CudaPinnedMemory&)            = delete;
    CudaPinnedMemory& operator=(const CudaPinnedMemory&) = delete;

    [[nodiscard]] void* host() const noexcept { return host_; }
private:
    [[noreturn]] static void fail_mapping(const char* operation) {
        throw HipError(std::string("expert helper CUDA mailbox: ") + operation + ": " +
                       std::generic_category().message(errno));
    }

    void unmap() const noexcept {
        if (munmap(host_, bytes_) != 0) { std::perror("expert mailbox unmap"); }
    }

    void* host_ = nullptr;
    std::size_t bytes_;
};

} // namespace

struct ExpertMailbox::Impl {
    static constexpr std::chrono::seconds kFaultCheckInterval{1};
    ExpertMailboxGeometry geometry;
    std::uint32_t capacity, split_capacity;
    ExpertPrefillRing prefill_ring;
    std::chrono::nanoseconds decode_round_bound; // from its begin
    std::size_t bytes;
    CudaPinnedMemory storage;
    HipHostRegistration registration;
    std::optional<HipBuffer> import_flags;
    // Indexed by ExpertDecodeRing; the split ring's entries are unused without a split ring.
    std::array<ExpertMailboxView, 2> host{}, cuda{}, hip{};
    ExpertPrefillView host_prefill, cuda_prefill, hip_prefill;
    // The active round's helper-side join (join_helper_streams): done, the CUDA stream's status
    // sampled before it, and the first HIP join failure. finish consumes and resets them.
    bool helper_joined     = false;
    cudaError_t cuda_query = cudaSuccess;
    std::exception_ptr hip_error;
    // Requests of the active prefill round; 0 for a decode round.
    std::uint32_t prefill_requests = 0;
    // Decode rings the active decode round publishes on: 1 (unsplit) or 2 (split).
    std::uint32_t round_rings        = 1;
    cudaStream_t cuda_stream         = nullptr;
    cudaStream_t publish_stream      = nullptr; // null: cuda_stream
    const HipStream* hip_stream      = nullptr;
    const HipStream* response_stream = nullptr;
    bool active                      = false;
    bool drained                     = true;
    bool host_cancel_requested       = false;
    ExpertWireFailure host_failure{.code = ExpertWireError::None, .side = ExpertWireSide::Host};
    std::mutex mutex;
    std::condition_variable_any wake;
    bool armed = false;
    std::chrono::steady_clock::time_point round_deadline;
    // When the watchdog next looks for a fault of the 5090 in a decode round.
    std::chrono::steady_clock::time_point fault_check;
    std::jthread watchdog;
    // Starting above 2^32 gives every publication word nonzero halves, so the startup exchange
    // transfers complete 64-bit words.
    std::uint64_t sequence = std::uint64_t{1} << 32;

    Impl(const ExpertMailboxGeometry& shape, std::uint32_t cap, std::uint32_t split,
         const ExpertPrefillRing& prefill, ExpertImportRoute route,
         std::chrono::nanoseconds request_wait)
        : geometry(shape), capacity(cap), split_capacity(split), prefill_ring(prefill),
          decode_round_bound(request_wait + std::chrono::nanoseconds{kExpertDecodeRoundMarginNs}),
          bytes(allocation_bytes(shape, cap, split, prefill)), storage(bytes),
          registration(storage.host(), bytes),
          host_prefill(
              prefill_view_at(storage.host(), shape, decode_bytes(shape, cap, split), prefill)),
          hip_prefill(prefill_view_at(registration.alias(), shape, decode_bytes(shape, cap, split),
                                      prefill)) {
        if (route == ExpertImportRoute::Mapped) {
            import_flags.emplace(sizeof(std::uint64_t) * shape.layers * (split == 0 ? 1 : 2));
            const HipStream zero;
            hip_zero(import_flags->data(), import_flags->size(), zero);
            zero.synchronize();
        }
        void* alias = nullptr;
        check(cudaHostGetDevicePointer(&alias, storage.host(), 0), "CUDA alias");
        for (const auto ring : {ExpertDecodeRing::Primary, ExpertDecodeRing::Split}) {
            const auto r = static_cast<std::size_t>(ring);
            if (ring == ExpertDecodeRing::Split && split == 0) { continue; }
            host[r]              = view_at(storage.host(), shape, cap, split, prefill, ring);
            cuda[r]              = view_at(alias, shape, cap, split, prefill, ring);
            cuda[r].hip_times    = nullptr;
            hip[r]               = view_at(registration.alias(), shape, cap, split, prefill, ring);
            host[r].import_route = cuda[r].import_route = hip[r].import_route = route;
            for (auto* view : {&host[r], &cuda[r], &hip[r]}) {
                view->request_wait_ns = static_cast<std::uint64_t>(request_wait.count());
            }
            if (import_flags) {
                hip[r].import_flags =
                    static_cast<std::uint64_t*>(import_flags->data()) + r * shape.layers;
            }
            std::swap(hip[r].failure, hip[r].peer_failure);
            for (std::uint32_t i = 0; i < shape.layers; ++i) {
                for (auto* view : {&cuda[r], &hip[r]}) {
                    view->slots[i].host_activations = host[r].slots[i].activations;
                    view->slots[i].host_ids         = host[r].slots[i].ids;
                    view->slots[i].host_weights     = host[r].slots[i].weights;
                }
            }
        }
        cuda_prefill = prefill_view_at(alias, shape, decode_bytes(shape, cap, split), prefill);
        std::swap(hip_prefill.failure, hip_prefill.peer_failure);
        for (std::uint32_t i = 0; i < prefill.entries; ++i) {
            for (auto* view : {&cuda_prefill, &hip_prefill}) {
                view->slots[i].host_activations = host_prefill.slots[i].activations;
                view->slots[i].host_scales      = host_prefill.slots[i].scales;
                view->slots[i].host_ids         = host_prefill.slots[i].ids;
                view->slots[i].host_weights     = host_prefill.slots[i].weights;
                view->slots[i].host_result      = host_prefill.slots[i].result;
            }
        }
        watchdog = std::jthread([this](const std::stop_token& stop) {
            std::unique_lock lock(mutex);
            while (!stop.stop_requested()) {
                wake.wait(lock, stop, [this] { return armed; });
                if (stop.stop_requested()) { break; }
                std::uint32_t pending         = 0;
                ExpertDecodeRing pending_ring = ExpertDecodeRing::Primary;
                bool complete                 = false;
                if (prefill_requests != 0) {
                    // The final request's response, published after every earlier one in the
                    // helper's stream order, completes a prefill round.
                    const auto last = prefill_requests - 1;
                    complete =
                        std::atomic_ref<std::uint64_t>(
                            host_prefill.slots[last % prefill_ring.entries].response->sequence)
                            .load(std::memory_order_acquire) ==
                        expert_prefill_ticket(sequence, last);
                } else {
                    // Every layer's response on every ring the round publishes on; `pending`
                    // ends at the first unpublished layer of the first incomplete ring,
                    // `pending_ring`.
                    complete = true;
                    for (std::uint32_t r = 0; complete && r < round_rings; ++r) {
                        pending      = 0;
                        pending_ring = static_cast<ExpertDecodeRing>(r);
                        while (pending < geometry.layers &&
                               expert_decode_sequence(std::atomic_ref<std::uint64_t>(
                                                          host[r].slots[pending].response->word)
                                                          .load(std::memory_order_acquire)) ==
                                   sequence) {
                            ++pending;
                        }
                        complete = pending == geometry.layers;
                    }
                }
                // Completion, not a later host finish call, ends the round's watchdog interval.
                if (complete) {
                    armed = false;
                    continue;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now >= round_deadline) {
                    // A host abort's cause, latched first, stays the round's failure.
                    if (!expert_wire_fatal(host_failure.code)) {
                        host_failure = {.code     = ExpertWireError::Deadline,
                                        .side     = ExpertWireSide::Host,
                                        .sequence = sequence,
                                        .layer    = pending,
                                        .ring     = pending_ring};
                    }
                    abort_round();
                    armed = false;
                    continue;
                }
                // A decode round this old waits for something. If the 5090 faulted, no request will
                // follow, and finish, blocked on the helper, would see the fault only after the
                // helper's request wait. finish reports the fault from the CUDA join.
                if (prefill_requests == 0 && now >= fault_check) {
                    const cudaError_t status = cudaStreamQuery(cuda_stream);
                    if (status != cudaSuccess && status != cudaErrorNotReady) {
                        abort_round();
                        armed = false;
                        continue;
                    }
                    fault_check = now + kFaultCheckInterval;
                }
                wake.wait_until(lock, stop,
                                std::min(round_deadline, now + std::chrono::milliseconds(10)),
                                [this] { return !armed; });
            }
        });
    }

    // Idle, unpoisoned boundary only (the caller checks). `requests` is 0 for a decode round of
    // `tokens` tokens whose primary packet has `first_tokens` columns (0: unsplit); a prefill
    // round has first_tokens 0. The decode publication word holds the sequence in 42 bits, so
    // the last round sequence is kExpertSequenceLimit - 1 (never reached in practice).
    std::uint64_t start_round(std::uint32_t tokens, std::uint32_t first_tokens,
                              std::uint32_t requests, std::chrono::nanoseconds deadline,
                              void* cuda_queue, const HipStream& hip_queue,
                              const HipStream* response_queue, void* publish_queue) {
        if (sequence + 1 >= kExpertSequenceLimit) {
            throw HipError("expert mailbox sequence exhausted");
        }
        helper_joined                 = false;
        cuda_query                    = cudaSuccess;
        hip_error                     = nullptr;
        cuda_stream                   = static_cast<cudaStream_t>(cuda_queue);
        publish_stream                = static_cast<cudaStream_t>(publish_queue);
        hip_stream                    = &hip_queue;
        response_stream               = response_queue;
        host[0].control->tokens       = tokens;
        host[0].control->first_tokens = first_tokens;
        host[0].control->sequence     = ++sequence;
        std::atomic_thread_fence(std::memory_order_release);
        {
            std::lock_guard lock(mutex);
            active                = true;
            drained               = false;
            host_cancel_requested = false;
            prefill_requests      = requests;
            round_rings           = first_tokens == 0 ? 1 : 2;
            const auto now        = std::chrono::steady_clock::now();
            round_deadline        = now + deadline;
            fault_check           = now + kFaultCheckInterval;
            armed                 = true;
        }
        wake.notify_all();
        return sequence;
    }

    // Only for an active round that ends in a typed Host failure (round deadline, runtime fault
    // or host abort), so it is never recovered: raises the cancellation line the decode waits stop
    // on and the abort line that also ends the prefill ticket waits, which ignore cancellation.
    // Both are host-only lines and guard no data.
    void abort_round() noexcept {
        std::atomic_ref<std::uint64_t>(host[0].cancellation->abort)
            .store(sequence, std::memory_order_release);
        std::atomic_ref<std::uint64_t>(host[0].cancellation->sequence)
            .store(sequence, std::memory_order_release);
    }

    void disarm() {
        std::lock_guard lock(mutex);
        armed = false;
        wake.notify_all();
    }

    // Only the host owner calls this after both runtime joins and watchdog disarm. Sequence
    // flags and payloads remain intact; only benign cancellation state can be reset for reuse.
    [[nodiscard]] bool recover_host_cancel() noexcept {
        if (active || !drained || !host_cancel_requested ||
            (host_failure.code != ExpertWireError::None &&
             host_failure.code != ExpertWireError::Cancelled)) {
            return false;
        }
        const auto benign = [this](const ExpertWireFailure& error) {
            return error.code == ExpertWireError::None ||
                   (error.code == ExpertWireError::Cancelled && error.sequence == sequence);
        };
        if (!benign(*host[0].failure) || !benign(*host[0].peer_failure)) { return false; }
        const std::uint32_t rings = split_capacity == 0 ? 1 : 2;
        for (std::uint32_t r = 0; r < rings; ++r) {
            for (std::uint32_t layer = 0; layer < geometry.layers; ++layer) {
                if (std::atomic_ref<std::uint64_t>(host[r].slots[layer].request->copy_guard)
                        .load(std::memory_order_acquire) != 0) {
                    host_failure = {.code     = ExpertWireError::Protocol,
                                    .side     = ExpertWireSide::Host,
                                    .sequence = sequence,
                                    .layer    = layer,
                                    .ring     = static_cast<ExpertDecodeRing>(r)};
                    return false;
                }
            }
        }
        for (auto* error : {host[0].failure, host[0].peer_failure}) {
            std::atomic_ref<ExpertWireError>(error->code)
                .store(ExpertWireError::None, std::memory_order_release);
        }
        for (std::uint32_t r = 0; r < rings; ++r) {
            for (std::uint32_t layer = 0; layer < geometry.layers; ++layer) {
                std::atomic_ref<std::uint64_t>(host[r].slots[layer].response->copy_guard)
                    .store(0, std::memory_order_release);
            }
        }
        std::atomic_ref<std::uint64_t>(host[0].cancellation->sequence)
            .store(0, std::memory_order_release);
        host_failure.code     = ExpertWireError::None;
        host_cancel_requested = false;
        return true;
    }

    // True unless the helper-side join of the active round found a runtime fault.
    [[nodiscard]] bool helper_join_clean() const noexcept {
        return !hip_error && (cuda_query == cudaSuccess || cuda_query == cudaErrorNotReady);
    }

    // The failure record failure() reports; only at an idle boundary.
    [[nodiscard]] ExpertWireFailure joined_failure() const noexcept;

    void stop_watchdog() {
        watchdog.request_stop();
        wake.notify_all();
        if (watchdog.joinable()) { watchdog.join(); }
    }
};

std::size_t ExpertMailbox::allocation_bytes(const ExpertMailboxGeometry& geometry,
                                            std::uint32_t capacity, std::uint32_t split_capacity,
                                            const ExpertPrefillRing& prefill) {
    if (!expert_mailbox_geometry_valid(geometry)) {
        throw std::invalid_argument("expert mailbox geometry outside the transfer kernels' range");
    }
    if (capacity == 0 || capacity > kExpertMailboxMaxTokens) {
        throw std::invalid_argument("expert mailbox capacity must be in [1," +
                                    std::to_string(kExpertMailboxMaxTokens) + "]");
    }
    if (split_capacity > kExpertMailboxMaxTokens) {
        throw std::invalid_argument("expert mailbox split capacity must be in [0," +
                                    std::to_string(kExpertMailboxMaxTokens) + "]");
    }
    if ((prefill.tokens == 0) != (prefill.entries == 0) ||
        prefill.entries > kExpertPrefillMaxEntries) {
        throw std::invalid_argument("expert mailbox prefill ring needs tokens and 1 to " +
                                    std::to_string(kExpertPrefillMaxEntries) + " entries");
    }
    return times_offset(geometry, capacity, split_capacity, prefill) + sizeof(ExpertHipRoundTimes);
}

ExpertMailbox::ExpertMailbox(const ExpertMailboxGeometry& geometry, std::uint32_t capacity,
                             std::uint32_t split_capacity, const ExpertPrefillRing& prefill,
                             ExpertImportRoute import_route, std::chrono::nanoseconds request_wait)
    : impl_(std::make_unique<Impl>(geometry, capacity, split_capacity, prefill, import_route,
                                   request_wait)) {}

const ExpertMailboxGeometry& ExpertMailbox::geometry() const noexcept { return impl_->geometry; }

ExpertMailbox::~ExpertMailbox() {
    cancel_and_drain();
    impl_->stop_watchdog();
    // Failed runtime joins cannot prove the aliases unreachable. Retain their owners until
    // process exit; normal and protocol-error drains still release everything normally.
    if (!impl_->drained) {
        std::fprintf(stderr, "expert mailbox retaining unjoined backing %p until process exit\n",
                     static_cast<void*>(impl_.release()));
    }
}

void ExpertMailbox::cancel_and_drain() noexcept {
    if (!impl_->active) {
        static_cast<void>(impl_->recover_host_cancel());
        return;
    }
    cancel();
    try {
        finish();
    } catch (...) {
        if (impl_->recover_host_cancel()) { return; }
        // Expected protocol/runtime failures are already sticky. An unexpected host exception
        // must also prevent reuse and retain backing whose quiescence cannot be established.
        if (impl_->active) {
            impl_->disarm();
            impl_->active       = false;
            impl_->drained      = false;
            impl_->host_failure = {.code     = ExpertWireError::Runtime,
                                   .side     = ExpertWireSide::Host,
                                   .sequence = impl_->sequence,
                                   .layer    = 0};
        }
        impl_->stop_watchdog();
        std::fprintf(stderr, "expert mailbox drain recorded failure for sequence=%llu\n",
                     static_cast<unsigned long long>(impl_->sequence));
    }
}

ExpertMailboxView ExpertMailbox::cuda_view(ExpertDecodeRing ring) const {
    return impl_->cuda[ring_index(ring, impl_->split_capacity)];
}

ExpertMailboxView ExpertMailbox::hip_view(ExpertDecodeRing ring) const {
    return impl_->hip[ring_index(ring, impl_->split_capacity)];
}

ExpertPrefillView ExpertMailbox::host_prefill_view() const noexcept { return impl_->host_prefill; }

ExpertPrefillView ExpertMailbox::cuda_prefill_view() const noexcept { return impl_->cuda_prefill; }

ExpertPrefillView ExpertMailbox::hip_prefill_view() const noexcept { return impl_->hip_prefill; }

std::size_t ExpertMailbox::bytes() const noexcept { return impl_->bytes; }

std::uint32_t ExpertMailbox::split_capacity() const noexcept { return impl_->split_capacity; }

const ExpertHipRoundTimes& ExpertMailbox::hip_round_times() const {
    if (impl_->active || !impl_->drained) {
        throw std::logic_error("expert mailbox round times are read only at a joined boundary");
    }
    return *impl_->host[0].hip_times;
}

const ExpertMailboxView& ExpertMailbox::host_view(ExpertDecodeRing ring) const {
    if (impl_->active || !impl_->drained) {
        throw std::logic_error("expert mailbox host view is read only at a joined boundary");
    }
    return impl_->host[ring_index(ring, impl_->split_capacity)];
}

std::uint64_t ExpertMailbox::begin(std::uint32_t tokens, std::uint32_t first_tokens,
                                   void* cuda_stream, const HipStream& hip_stream,
                                   void* publish_stream) {
    if (impl_->active) { throw std::logic_error("expert mailbox round still active"); }
    const bool whole = first_tokens == 0 && tokens != 0 && tokens <= impl_->capacity;
    const bool split = first_tokens != 0 && first_tokens < tokens &&
                       first_tokens <= impl_->capacity &&
                       tokens - first_tokens <= impl_->split_capacity;
    if (!whole && !split) {
        throw std::invalid_argument("expert mailbox round shape exceeds its rings' capacity");
    }
    if (failure().code != ExpertWireError::None) { throw HipError("expert mailbox is poisoned"); }
    return impl_->start_round(tokens, first_tokens, 0, impl_->decode_round_bound, cuda_stream,
                              hip_stream, nullptr, publish_stream);
}

std::uint64_t ExpertMailbox::begin_prefill(std::uint32_t requests, std::uint32_t outstanding,
                                           void* cuda_stream, const HipStream& hip_stream,
                                           const HipStream& response_stream, void* publish_stream) {
    if (impl_->active) { throw std::logic_error("expert mailbox round still active"); }
    if (impl_->prefill_ring.entries == 0) {
        throw std::logic_error("expert mailbox has no prefill ring");
    }
    if (outstanding == 0 || outstanding > impl_->prefill_ring.entries) {
        throw std::invalid_argument("expert mailbox prefill round keeps " +
                                    std::to_string(outstanding) + " requests outstanding in " +
                                    std::to_string(impl_->prefill_ring.entries) + " ring entries");
    }
    if (requests == 0 || requests > kExpertPrefillMaxRequests) {
        throw std::invalid_argument("expert mailbox prefill round request count out of range");
    }
    if (failure().code != ExpertWireError::None) { throw HipError("expert mailbox is poisoned"); }
    return impl_->start_round(impl_->prefill_ring.tokens, 0, requests,
                              std::chrono::nanoseconds(kExpertPrefillRoundNs), cuda_stream,
                              hip_stream, &response_stream, publish_stream);
}

void ExpertMailbox::cancel() noexcept {
    if (impl_->active) {
        impl_->host_cancel_requested = true;
        std::atomic_ref<std::uint64_t>(impl_->host[0].cancellation->sequence)
            .store(impl_->sequence, std::memory_order_release);
    }
}

void ExpertMailbox::abort(ExpertHostAbort cause) noexcept {
    if (!impl_->active) { return; }
    {
        // The watchdog latches its deadline under the same lock; the first fatal cause stays.
        const std::lock_guard lock(impl_->mutex);
        if (!expert_wire_fatal(impl_->host_failure.code)) {
            impl_->host_failure = {.code     = cause == ExpertHostAbort::Runtime
                                                   ? ExpertWireError::Runtime
                                                   : ExpertWireError::OtherHelper,
                                   .side     = ExpertWireSide::Host,
                                   .sequence = impl_->sequence,
                                   .layer    = 0};
        }
    }
    impl_->abort_round();
}

ExpertWireFailure ExpertMailbox::failure() const {
    // Read only at a joined boundary; each side release-publishes its code after the details.
    if (impl_->active) {
        throw std::logic_error("mailbox failure details require a joined boundary");
    }
    return impl_->joined_failure();
}

ExpertWireError ExpertMailbox::settled_error() const noexcept {
    if (impl_->active) { return ExpertWireError::None; }
    return impl_->drained ? impl_->joined_failure().code : impl_->host_failure.code;
}

bool ExpertMailbox::poisoned() const noexcept {
    return !impl_->active && (!impl_->drained || expert_wire_fatal(impl_->joined_failure().code));
}

ExpertWireFailure ExpertMailbox::Impl::joined_failure() const noexcept {
    const auto& cuda_side = *host[0].failure;
    const auto& hip_side  = *host[0].peer_failure;
    // A cross-helper abort is a consequence: this helper's own fatal device record of the round
    // stays its first fatal record. Every other Host record is the cause.
    if (host_failure.code != ExpertWireError::None &&
        (host_failure.code != ExpertWireError::OtherHelper ||
         (!expert_wire_fatal(cuda_side.code) && !expert_wire_fatal(hip_side.code)))) {
        return host_failure;
    }
    if (cuda_side.code == ExpertWireError::None) { return hip_side; }
    if (hip_side.code == ExpertWireError::None) { return cuda_side; }
    // A cascading cancellation must not hide a peer's fatal cause.
    if (cuda_side.code == ExpertWireError::Cancelled &&
        hip_side.code != ExpertWireError::Cancelled) {
        return hip_side;
    }
    if (hip_side.code == ExpertWireError::Cancelled &&
        cuda_side.code != ExpertWireError::Cancelled) {
        return cuda_side;
    }
    // Simultaneous independent faults have no cross-device happens-before order. Choose the
    // earliest layer, CUDA on a tie; neither record can be overwritten by a cascading error.
    return hip_side.layer < cuda_side.layer ? hip_side : cuda_side;
}

bool ExpertMailbox::join_helper_streams() noexcept {
    if (!impl_->active || impl_->helper_joined) { return impl_->helper_join_clean(); }
    impl_->cuda_query = cudaStreamQuery(impl_->cuda_stream);
    // A runtime fault always ends in a Host Runtime failure in finish, so it aborts the round:
    // the peer's prefill waits then stop at once instead of each running out its own deadline.
    if (impl_->cuda_query != cudaSuccess && impl_->cuda_query != cudaErrorNotReady) {
        impl_->abort_round();
    }
    const auto join_hip = [this](const HipStream& stream) {
        try {
            stream.synchronize();
        } catch (...) {
            if (!impl_->hip_error) { impl_->hip_error = std::current_exception(); }
            impl_->abort_round();
        }
    };
    join_hip(*impl_->hip_stream);
    if (impl_->response_stream != nullptr && impl_->response_stream != impl_->hip_stream) {
        join_hip(*impl_->response_stream);
    }
    impl_->helper_joined = true;
    return impl_->helper_join_clean();
}

void ExpertMailbox::finish() {
    if (!impl_->active) {
        check_failure(failure());
        return;
    }
    static_cast<void>(join_helper_streams());
    const auto query             = impl_->cuda_query;
    std::exception_ptr hip_error = std::exchange(impl_->hip_error, nullptr);
    impl_->helper_joined         = false;
    // No polling/sleep quantum on the completion path. The persistent watchdog remains armed
    // during the blocking joins, unless all response words of the round have already been
    // published.
    auto status = cudaStreamSynchronize(impl_->cuda_stream);
    if (impl_->publish_stream != nullptr) {
        const auto published = cudaStreamSynchronize(impl_->publish_stream);
        if (status == cudaSuccess) { status = published; }
    }
    impl_->disarm();
    impl_->active  = false;
    impl_->drained = status == cudaSuccess && !hip_error;
    if (!impl_->drained || (query != cudaSuccess && query != cudaErrorNotReady)) {
        impl_->host_failure = {.code     = ExpertWireError::Runtime,
                               .side     = ExpertWireSide::Host,
                               .sequence = impl_->sequence,
                               .layer    = 0};
        // A poisoned mailbox cannot begin again. Join its watchdog before reporting failure.
        impl_->stop_watchdog();
        // Runtime failure prevents alias reuse even if the other stream joined successfully.
        if (hip_error) {
            try {
                std::rethrow_exception(hip_error);
            } catch (const std::exception& error) {
                throw HipError("expert mailbox HIP join sequence=" +
                               std::to_string(impl_->sequence) + ": " + error.what());
            }
        }
        throw HipError("expert mailbox CUDA join sequence=" + std::to_string(impl_->sequence) +
                       " side=Host: " + cudaGetErrorString(status != cudaSuccess ? status : query));
    }
    if (failure().code == ExpertWireError::None &&
        std::atomic_ref<std::uint64_t>(impl_->host[0].cancellation->sequence)
                .load(std::memory_order_acquire) == impl_->sequence) {
        impl_->host_failure = {.code     = ExpertWireError::Cancelled,
                               .side     = ExpertWireSide::Host,
                               .sequence = impl_->sequence,
                               .layer    = 0};
    }
    check_failure(failure());
}

bool ExpertMailbox::drained() const noexcept { return impl_->drained; }

void qualify_expert_mailbox(ExpertMailbox& mailbox, void* cuda_stream,
                            const HipStream& hip_stream) {
    struct DeviceAllocation {
        void* pointer = nullptr;

        explicit DeviceAllocation(std::size_t bytes) {
            check(cudaMalloc(&pointer, bytes), "nonce allocation");
        }

        ~DeviceAllocation() {
            const auto status = cudaFree(pointer);
            if (status != cudaSuccess) {
                std::fprintf(stderr, "expert mailbox nonce release: %s\n",
                             cudaGetErrorString(status));
            }
        }
    };

    constexpr std::uint32_t kNonce        = 0xe3a97125U;
    const ExpertMailboxGeometry& geometry = mailbox.geometry();
    const std::size_t activation_bytes    = geometry.activation_bytes;
    const std::size_t scale_bytes         = geometry.scale_bytes;
    const std::size_t route_bytes         = expert_route_plane_bytes(geometry);
    const std::size_t result_bytes        = geometry.result_bytes;
    // One column: its activation and scale rows as one nonce block (the scale bytes are compared
    // as raw words), its route planes and its response.
    std::vector<std::uint32_t> input((activation_bytes + scale_bytes) / 4),
        metadata(route_bytes / 4), output(result_bytes / 4);
    for (std::uint32_t i = 0; i < input.size(); ++i) { input[i] = kNonce ^ i; }
    for (std::uint32_t i = 0; i < metadata.size(); ++i) { metadata[i] = kNonce ^ (i << 8); }
    for (std::uint32_t i = 0; i < output.size(); ++i) { output[i] = ~kNonce ^ (i * 0x01010101U); }
    // A zero-byte scale plane still gets a one-unit buffer, so every pointer is valid.
    const std::size_t scale_buffer = std::max<std::size_t>(scale_bytes, 16);
    DeviceAllocation x(activation_bytes), scales(scale_buffer), ids(route_bytes),
        weights(route_bytes), partial(result_bytes), count(4);
    HipBuffer hx(activation_bytes), hs(scale_buffer), hi(route_bytes), hw(route_bytes),
        hp(result_bytes), hn(4), publication(sizeof(std::uint64_t));
    const std::uint32_t n = 1;
    check(cudaMemcpy(x.pointer, input.data(), activation_bytes, cudaMemcpyHostToDevice),
          "nonce input");
    if (scale_bytes != 0) {
        check(cudaMemcpy(scales.pointer, input.data() + activation_bytes / 4, scale_bytes,
                         cudaMemcpyHostToDevice),
              "nonce scales");
    }
    check(cudaMemcpy(ids.pointer, metadata.data(), route_bytes, cudaMemcpyHostToDevice),
          "nonce ids");
    check(cudaMemcpy(weights.pointer, metadata.data(), route_bytes, cudaMemcpyHostToDevice),
          "nonce weights");
    check(cudaMemcpy(count.pointer, &n, 4, cudaMemcpyHostToDevice), "nonce count");
    hip_copy_to_device(hp.data(), output.data(), result_bytes, hip_stream);
    hip_stream.synchronize();
    // One unsplit round on the primary ring, then, with a split ring, one split round of a
    // one-column packet on each ring. Every exchange moves the same nonce payloads.
    const auto exchange = [&](ExpertDecodeRing ring, void* destination) {
        expert_mailbox_hip_import(mailbox.hip_view(ring), 0, hx.data(), hs.data(), hi.data(),
                                  hw.data(), static_cast<std::uint32_t*>(hn.data()),
                                  static_cast<std::uint64_t*>(publication.data()), 1, hip_stream);
        expert_mailbox_hip_store_partial(
            mailbox.hip_view(ring), 0, hp.data(), static_cast<std::uint32_t*>(hn.data()),
            static_cast<std::uint64_t*>(publication.data()), 1, hip_stream);
        expert_mailbox_cuda_publish(mailbox.cuda_view(ring), 0, x.pointer, scales.pointer,
                                    ids.pointer, weights.pointer,
                                    static_cast<std::uint32_t*>(count.pointer), 1, cuda_stream);
        expert_mailbox_cuda_acquire(mailbox.cuda_view(ring), 0,
                                    static_cast<std::uint32_t*>(count.pointer), destination,
                                    cuda_stream);
    };
    const auto check_response = [&](const DeviceAllocation& response) {
        std::vector<std::uint32_t> actual(output.size());
        check(cudaMemcpy(actual.data(), response.pointer, result_bytes, cudaMemcpyDeviceToHost),
              "nonce response");
        if (actual != output) { throw HipError("expert helper startup nonce response mismatch"); }
    };
    const bool split = mailbox.split_capacity() != 0;
    try {
        static_cast<void>(mailbox.begin(1, 0, cuda_stream, hip_stream));
        exchange(ExpertDecodeRing::Primary, partial.pointer);
        mailbox.finish();
    } catch (...) {
        mailbox.cancel_and_drain();
        throw;
    }
    check_response(partial);
    if (split) {
        DeviceAllocation second(result_bytes);
        check(cudaMemset(partial.pointer, 0, result_bytes), "nonce clear");
        try {
            static_cast<void>(mailbox.begin(2, 1, cuda_stream, hip_stream));
            exchange(ExpertDecodeRing::Primary, partial.pointer);
            exchange(ExpertDecodeRing::Split, second.pointer);
            mailbox.finish();
        } catch (...) {
            mailbox.cancel_and_drain();
            throw;
        }
        check_response(partial);
        check_response(second);
    }
    std::vector<std::uint32_t> actual(input.size());
    hip_copy_to_host(actual.data(), hx.data(), activation_bytes, hip_stream);
    if (scale_bytes != 0) {
        hip_copy_to_host(actual.data() + activation_bytes / 4, hs.data(), scale_bytes, hip_stream);
    }
    hip_stream.synchronize();
    if (actual != input) { throw HipError("expert helper startup nonce input mismatch"); }
    for (const auto* plane : {&hi, &hw}) {
        hip_copy_to_host(actual.data(), plane->data(), route_bytes, hip_stream);
        hip_stream.synchronize();
        if (!std::equal(metadata.begin(), metadata.end(), actual.begin())) {
            throw HipError("expert helper startup nonce metadata mismatch");
        }
    }
}
} // namespace ninfer
