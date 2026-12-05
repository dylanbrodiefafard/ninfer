#include "core/expert_mailbox.h"

#include <hip/hip_runtime.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {
// Polling loads are relaxed, so independent loads are in flight together (one mapped round trip),
// where each system acquire would wait for its own round trip and cache invalidation. Drain and
// failure flags guard no data; a matching request word becomes the acquire of the payload
// through the system acquire fence that follows the match (acquire_request, observe_request).
__device__ std::uint64_t relaxed(const std::uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ ExpertWireError failure_code(const ExpertWireFailure* failure) {
    return static_cast<ExpertWireError>(
        __hip_atomic_load(reinterpret_cast<const std::uint32_t*>(&failure->code),
                          __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
}

__device__ bool failed(const ExpertWireLines& view) {
    const auto own = failure_code(view.failure), peer = failure_code(view.peer_failure);
    return own != ExpertWireError::None || peer != ExpertWireError::None;
}

__device__ void fail(const ExpertWireLines& view, ExpertDecodeRing ring, std::uint32_t layer,
                     ExpertWireError code) {
    // One HIP writer stream, one leader per serialized kernel; never RMW a CUDA/CPU-owned line.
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
        view.failure->ring     = ring;
        // The system-scope release store orders the detail stores before the code.
        __hip_atomic_store(reinterpret_cast<std::uint32_t*>(&view.failure->code),
                           static_cast<std::uint32_t>(code), __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// A decode slot's failure names its ring; a prefill entry's names the primary ring.
__device__ void fail(const ExpertMailboxView& view, std::uint32_t layer, ExpertWireError code) {
    fail(view, view.ring, layer, code);
}

__device__ void fail(const ExpertPrefillView& view, std::uint32_t layer, ExpertWireError code) {
    fail(view, ExpertDecodeRing::Primary, layer, code);
}

__device__ bool cancelled(const ExpertWireLines& view, std::uint64_t sequence) {
    const auto cancel = relaxed(&view.cancellation->sequence);
    return (cancel == sequence) | failed(view);
}

// Drain flags of the prefill ticket waits: the host's abort of this round or a fatal code on
// either failure line, never benign cancellation.
__device__ bool aborted(const ExpertWireLines& view, std::uint64_t sequence) {
    const auto host_abort = relaxed(&view.cancellation->abort);
    const auto own = failure_code(view.failure), peer = failure_code(view.peer_failure);
    const bool own_fatal = expert_wire_fatal(own), peer_fatal = expert_wire_fatal(peer);
    return (host_abort == sequence) | own_fatal | peer_fatal;
}

// A native vector of one 16-byte copy unit. HIP's uint4 is a union-based struct that the
// compiler does not promote out of a local array, so a batch of them lives in scratch, and each
// mapped load then waits for itself before its scratch store; a batch of native vectors stays in
// VGPRs and its loads are in flight together.
using CopyUnit = std::uint32_t __attribute__((ext_vector_type(4)));

// One CTA of kThreads threads, launched with exactly kThreads, copies `units` 16-byte units:
// thread i owns units i + k * kThreads. Every batch issues its kBatch loads before any of its
// stores, so a latency-bound mapped source keeps kBatch x 16 x kThreads bytes in flight per CTA.
// Loads past the end read the last unit (units > 0 inside the loop), and their stores are
// predicated off. Bases are 16-byte aligned.
template <std::uint32_t kThreads, std::uint32_t kBatch>
__device__ void copy_units(CopyUnit* __restrict__ destination,
                           const CopyUnit* __restrict__ source, std::uint32_t units) {
    for (std::uint32_t base = threadIdx.x; base < units; base += kBatch * kThreads) {
        CopyUnit staged[kBatch];
#pragma unroll
        for (std::uint32_t k = 0; k < kBatch; ++k) {
            const auto i = base + k * kThreads;
            staged[k]    = source[i < units ? i : units - 1];
        }
#pragma unroll
        for (std::uint32_t k = 0; k < kBatch; ++k) {
            const auto i = base + k * kThreads;
            if (i < units) { destination[i] = staged[k]; }
        }
    }
}

// Copies whole activation, scale or response rows (multiples of 16 bytes for every valid
// geometry) with a CTA of kThreads threads: bases are 16-byte aligned and `bytes` is at most
// kExpertMailboxMaxTokens * kExpertMailboxMaxResultBytes, below 2^32.
template <std::uint32_t kThreads, std::uint32_t kBatch>
__device__ void copy_rows(void* destination, const void* source, std::uint32_t bytes) {
    static_assert(kExpertActivationBytes % 16 == 0 && kExpertMailboxMaxResultBytes % 16 == 0);
    copy_units<kThreads, kBatch>(static_cast<CopyUnit*>(destination),
                                 static_cast<const CopyUnit*>(source), bytes / 16);
}

// One import CTA copies four compact activation rows on Mapped at every width and on Split48
// below kExpertMailboxDmaTokens: 4 x 5120 bytes are 1280 units, all loaded in one batch of
// kImportBatch per thread. Their scale rows (at most 4 x 640 bytes, 160 units) take one more batch
// of one unit per thread.
constexpr std::uint32_t kImportTokens  = 4;
constexpr std::uint32_t kImportThreads = 256;
constexpr std::uint32_t kImportBatch =
    kImportTokens * kExpertActivationBytes / 16 / kImportThreads;
static_assert(kImportBatch * kImportThreads * 16 == kImportTokens * kExpertActivationBytes);

// store_partial's single CTA copies response rows in batches of 16 units per thread.
constexpr std::uint32_t kStoreThreads = 256;
constexpr std::uint32_t kStoreBatch   = 16;

// Split48 at or above kExpertMailboxDmaTokens uses one CTA before request DMA of all T rows.
// Mapped at every width, and narrower Split48, use one CTA per kImportTokens columns of capacity
// T plus a final route-plane CTA.
constexpr std::uint32_t import_blocks(ExpertImportRoute route, std::uint32_t tokens) {
    return expert_request_dma(route, tokens) ? 1 : (tokens + kImportTokens - 1) / kImportTokens + 1;
}
// Mapped's copy CTAs wait on CTA 0, so the whole grid must be co-resident: at most 33 CTAs of
// kImportThreads, one wave on gfx1201's 64 compute units.
static_assert(import_blocks(ExpertImportRoute::Mapped, kExpertMailboxMaxTokens) == 33);

static_assert(4 * kExpertMailboxMaxScaleBytes / 16 <= kImportThreads);
// uint4 units per thread of the route CTA for the widest compact route plane (two at 128 columns
// of ten routes).
constexpr std::uint32_t kRouteUnitsPerThread =
    (kExpertMailboxMaxTokens * 4 * kExpertMailboxMaxRoutes / 16 + kImportThreads - 1) /
    kImportThreads;

// The route-plane CTA's copy of compact tokens [0, n), n <= kExpertMailboxMaxTokens, with
// `plane_bytes` = 4 routes bytes per token: thread i loads units i + k kImportThreads
// (k < kRouteUnitsPerThread) of both planes before storing any, so the two planes cost one mapped
// round trip. A plane of n rows that is not a multiple of 16 bytes leaves a tail of one to three
// U32 words, which threads 0-2 copy. Bases are 16-byte aligned.
__device__ void copy_route_planes(void* ids, void* weights, const void* id_source,
                                  const void* weight_source, std::uint32_t n,
                                  std::uint32_t plane_bytes) {
    const std::uint32_t bytes = n * plane_bytes;
    const std::uint32_t units = bytes / 16;
    const std::uint32_t i     = threadIdx.x;
    uint4 id_units[kRouteUnitsPerThread];
    uint4 weight_units[kRouteUnitsPerThread];
#pragma unroll
    for (std::uint32_t k = 0; k < kRouteUnitsPerThread; ++k) {
        const std::uint32_t unit = i + k * kImportThreads;
        if (unit < units) {
            id_units[k]     = static_cast<const uint4*>(id_source)[unit];
            weight_units[k] = static_cast<const uint4*>(weight_source)[unit];
        }
    }
#pragma unroll
    for (std::uint32_t k = 0; k < kRouteUnitsPerThread; ++k) {
        const std::uint32_t unit = i + k * kImportThreads;
        if (unit < units) {
            static_cast<uint4*>(ids)[unit]     = id_units[k];
            static_cast<uint4*>(weights)[unit] = weight_units[k];
        }
    }
    if (i < (bytes % 16) / 4) {
        const std::uint32_t word = units * 4 + i;
        const auto id            = static_cast<const std::uint32_t*>(id_source)[word];
        const auto weight        = static_cast<const std::uint32_t*>(weight_source)[word];
        static_cast<std::uint32_t*>(ids)[word]     = id;
        static_cast<std::uint32_t*>(weights)[word] = weight;
    }
}

// A matched request word (its sequence is this round's). Valid: a Work or Skip word that
// describes exactly this layer's packet of the graph's `tokens` columns, which the view's ring
// carries this round (`packet`, expert_packet_tokens). Failed: the CUDA writer found its packet
// invalid and recorded Protocol before publishing. Invalid: anything else.
enum class RequestWord : std::uint32_t { Valid, Failed, Invalid };

__device__ RequestWord classify_request(std::uint64_t word, std::uint32_t layer,
                                        std::uint32_t tokens, std::uint32_t packet) {
    if (expert_decode_failed(word)) { return RequestWord::Failed; }
    return tokens == packet && expert_decode_packet_valid(word, layer, tokens)
               ? RequestWord::Valid
               : RequestWord::Invalid;
}

// Leader of import CTA 0, the layer's single HIP failure writer. Performs the bounded system
// acquire of request `layer` and returns its compact count, which it also writes for the helper Op
// (zero on SKIP/error), and stages response `layer`'s publication word in *publication (Failed when
// the import failed or was cancelled), which the helper Op's completion signal release-stores into
// the response word after the Op's last payload store.
// Each poll issues the request word and drain-flag loads together, one mapped round trip; the
// ingress loads before the loop are not used until the first poll's loads have been issued, so
// they share its round trip. A drain flag seen with the match still drains. The matched word
// carries every field the import checks, so the system acquire fence that follows the match makes
// the relaxed word load the acquire, and the payload reads follow without another mapped load.
// A Failed word records Cancelled: the writer's Protocol record, visible after the fence, makes it
// a no-op and keeps the cause. A request observed published and valid is imported even if
// cancellation arrives later: its writer completed every payload store before publishing and
// publishes a layer once per round, so no writer store can race the import or the request DMA;
// the host licenses no cancelled round. The wall clock has the constant frequency queried by the
// host (not the variable shader clock).
template <ExpertImportRoute Route>
__device__ std::uint64_t acquire_request(const ExpertMailboxView& view, std::uint32_t layer,
                                         std::uint32_t* count, std::uint64_t* publication,
                                         std::uint32_t tokens, std::uint64_t deadline_ticks) {
    // Taken before the ingress reads, so their mapped round trip counts toward this import's wait
    // (import_start) and its deadline.
    const auto start                = static_cast<std::uint64_t>(wall_clock64());
    auto* const header              = view.slots[layer].request;
    const std::uint64_t sequence    = view.control->sequence;
    const std::uint32_t round_tokens = view.control->tokens;
    const std::uint32_t first_tokens = view.control->first_tokens;
    std::optional<std::uint32_t> n;
    // The first poll is peeled so that its loads issue with the ingress loads: the compiler
    // completes every load live into a loop before entering it.
    auto seen = relaxed(&header->word);
    auto stop = cancelled(view, sequence);
    for (;; seen = relaxed(&header->word), stop = cancelled(view, sequence)) {
        if (stop) { break; }
        if (expert_decode_sequence(seen) == sequence) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const std::uint32_t packet = expert_packet_tokens(view.ring, round_tokens, first_tokens);
            switch (classify_request(seen, layer, tokens, packet)) {
            case RequestWord::Valid:
                n = expert_decode_compact(seen);
                break;
            case RequestWord::Failed:
                break;
            case RequestWord::Invalid:
                fail(view, layer, ExpertWireError::Protocol);
                break;
            }
            break;
        }
        if (static_cast<std::uint64_t>(wall_clock64()) - start >= deadline_ticks) {
            fail(view, layer, ExpertWireError::Deadline);
            break;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    if (!n) {
        fail(view, layer, ExpertWireError::Cancelled);
        // Failed request-DMA imports still have their DMA nodes. Seal the source against future
        // writers, joining an already-claimed writer before those DMA nodes may execute. The
        // mapped route reads no payload after a failed wait, so it needs no seal.
        if (expert_request_dma(Route, tokens)) {
            __hip_atomic_store(&view.slots[layer].response->copy_guard, sequence, __ATOMIC_SEQ_CST,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            const auto seal_start = static_cast<std::uint64_t>(wall_clock64());
            while (__hip_atomic_load(&header->copy_guard, __ATOMIC_SEQ_CST,
                                     __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                if (static_cast<std::uint64_t>(wall_clock64()) - seal_start >= deadline_ticks) {
                    // The round is poisoned and count stays zero. Never abort the process for a
                    // failed publisher; fixed DMA bytes cannot license any helper jobs.
                    fail(view, layer, ExpertWireError::Deadline);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    const std::uint32_t compact = n.value_or(0);
    // Relaxed system-scope stores: the response publication's system release that follows in
    // stream order (or the round-end fence) writes them back before the host reads them.
    auto& times = view.hip_times->hip[static_cast<std::uint32_t>(view.ring)][layer];
    __hip_atomic_store(&times.import_start, start, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&times.import_acquired, static_cast<std::uint64_t>(wall_clock64()),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const auto word = n ? expert_decode_word(sequence, layer,
                                             compact == 0 ? ExpertDecodeStatus::Skip
                                                          : ExpertDecodeStatus::Work,
                                             tokens, compact)
                        : expert_decode_word(sequence, layer, ExpertDecodeStatus::Failed, 0, 0);
    *count       = compact;
    *publication = word;
    return word;
}

// Mapped copy-CTA leaders poll only their ring's VRAM word. Payload visibility relies on the
// system request acquire carrying through the agent release/acquire to mapped host reads.
// CTA 0 is resident and hands off even after a bounded failed wait. Sequence and layer tags
// distinguish earlier replays, so the graph never has to clear the word.
__device__ std::uint32_t await_import_leader(const ExpertMailboxView& view, std::uint32_t layer) {
    const std::uint64_t sequence = view.control->sequence;
    const auto* flag = &view.import_flags[layer];
    for (;;) {
        const auto word = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (expert_decode_sequence(word) == sequence && expert_decode_layer(word) == layer) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            return expert_decode_compact(word);
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

// Leader of every other import CTA: the same acquire and classification, but no deadline, no
// failure record and no staging. CTA 0 runs in every import, and every way its leader
// stops without the request becoming visible (cancellation, deadline, seal) leaves a
// cancellation or failure code that cancelled() observes, so this wait ends within that leader's
// deadline. A CTA that stops early or sees anything but a valid word copies nothing; that happens
// only in a cancelled or failed round, whose response the CUDA consumer and the host never license.
__device__ std::uint32_t observe_request(const ExpertMailboxView& view, std::uint32_t layer,
                                         std::uint32_t tokens) {
    auto* const header               = view.slots[layer].request;
    const std::uint64_t sequence     = view.control->sequence;
    const std::uint32_t round_tokens = view.control->tokens;
    const std::uint32_t first_tokens = view.control->first_tokens;
    // The first poll is peeled, as in acquire_request.
    auto seen = relaxed(&header->word);
    auto stop = cancelled(view, sequence);
    for (;; seen = relaxed(&header->word), stop = cancelled(view, sequence)) {
        if (stop) { return 0; }
        if (expert_decode_sequence(seen) == sequence) {
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const std::uint32_t packet = expert_packet_tokens(view.ring, round_tokens, first_tokens);
            return classify_request(seen, layer, tokens, packet) == RequestWord::Valid
                       ? expert_decode_compact(seen)
                       : 0;
        }
        __builtin_amdgcn_s_sleep(1);
    }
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
                  std::uint32_t tokens, std::uint64_t deadline_ticks) {
    __shared__ std::uint32_t n;
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            const auto word =
                acquire_request<Route>(view, layer, count, publication, tokens, deadline_ticks);
            if constexpr (Route == ExpertImportRoute::Mapped) {
                // Publish after every acquire result, including SKIP and failures. The copy
                // CTAs rely on this handoff to terminate their waits.
                __hip_atomic_store(&view.import_flags[layer], word, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
            n = expert_decode_compact(word);
        } else if constexpr (Route == ExpertImportRoute::Mapped) {
            n = await_import_leader(view, layer);
        } else {
            n = observe_request(view, layer, tokens);
        }
    }
    __syncthreads();
    if (expert_request_dma(Route, tokens)) { return; }
    const std::uint32_t first = blockIdx.x * kImportTokens;
    if (first < n) {
        const auto offset = static_cast<std::size_t>(first) * kExpertActivationBytes;
        const std::uint32_t rows = n - first < kImportTokens ? n - first : kImportTokens;
        copy_rows<kImportThreads, kImportBatch>(
            x + offset, static_cast<const std::byte*>(view.slots[layer].activations) + offset,
            rows * kExpertActivationBytes);
        if (const std::uint32_t scale_bytes = view.geometry.scale_bytes; scale_bytes != 0) {
            const auto scale_offset = static_cast<std::size_t>(first) * scale_bytes;
            copy_rows<kImportThreads, 1>(
                scales + scale_offset,
                static_cast<const std::byte*>(
                    expert_slot_scales(view.slots[layer].activations, view.capacity)) +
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
    const auto* header           = view.slots[request % kExpertPrefillRing].request;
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
    auto* header                 = view.slots[request % kExpertPrefillRing].response;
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

void expert_mailbox_hip_import(ExpertMailboxView view, std::uint32_t layer, void* x, void* scales,
                               void* ids, void* weights, std::uint32_t* count,
                               std::uint64_t* publication, std::uint32_t tokens,
                               const HipStream& stream) {
    stream.bind();
    validate(layer, tokens, view);
    int device = 0, khz = 0;
    check(hipGetDevice(&device), "current device");
    check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device), "wall clock rate");
    if (khz <= 0) { throw HipError("expert helper has no constant wall clock"); }
    const auto ticks = static_cast<std::uint64_t>(khz) * (kExpertLayerDeadlineNs / 1'000'000);
    const auto grid = import_blocks(view.import_route, tokens);
    const auto queue = static_cast<hipStream_t>(stream.get());
    if (view.import_route == ExpertImportRoute::Mapped) {
        import_packet<ExpertImportRoute::Mapped><<<grid, kImportThreads, 0, queue>>>(
            view, layer, static_cast<std::byte*>(x), static_cast<std::byte*>(scales), ids, weights,
            count, publication, tokens, ticks);
    } else {
        import_packet<ExpertImportRoute::Split48><<<grid, kImportThreads, 0, queue>>>(
            view, layer, static_cast<std::byte*>(x), static_cast<std::byte*>(scales), ids, weights,
            count, publication, tokens, ticks);
    }
    check(hipGetLastError(), "import launch");
    if (expert_request_dma(view.import_route, tokens)) {
        const std::size_t columns     = tokens;
        const std::size_t route_bytes = expert_route_plane_bytes(view.geometry);
        hip_copy_to_device(x, view.slots[layer].host_activations, columns * kExpertActivationBytes,
                           stream);
        if (view.geometry.scale_bytes != 0) {
            hip_copy_to_device(
                scales, expert_slot_scales(view.slots[layer].host_activations, view.capacity),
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
    if (!expert_prefill_shape_valid(shape, view.geometry, view.capacity)) {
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
    const auto& entry             = view.slots[shape.request % kExpertPrefillRing];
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
    if (!expert_prefill_shape_valid(shape, view.geometry, view.capacity)) {
        throw std::invalid_argument("expert HIP mailbox prefill shape out of range");
    }
    hip_copy_to_host(view.slots[shape.request % kExpertPrefillRing].host_result, result,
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
