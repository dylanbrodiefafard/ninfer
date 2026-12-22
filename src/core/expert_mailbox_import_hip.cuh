#pragma once

#include "core/expert_mailbox.h"

#include <hip/hip_runtime.h>

#include <optional>

namespace ninfer::mailbox_hip {
// The bounds of one decode import's waits in ticks of its device's constant wall clock.
struct ImportWaitTicks {
    std::uint64_t request; // for the layer's request (ExpertMailboxView::request_wait_ns)
    std::uint64_t seal;    // for a claimed writer of a sealed slot (kExpertSealWaitNs)
};

// Validates the packet shape, binds its stream and converts the waits to that device's ticks.
[[nodiscard]] ImportWaitTicks import_wait_ticks(const ExpertMailboxView& view, std::uint32_t layer,
                                                std::uint32_t tokens, const HipStream& stream);

// Polling loads are relaxed, so independent loads are in flight together (one mapped round trip),
// where each system acquire would wait for its own round trip and cache invalidation. Drain and
// failure flags guard no data; a matching request word becomes the acquire of the payload
// through the system acquire fence that follows the match (acquire_request, observe_request).
__device__ inline std::uint64_t relaxed(const std::uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ inline ExpertWireError failure_code(const ExpertWireFailure* failure) {
    return static_cast<ExpertWireError>(
        __hip_atomic_load(reinterpret_cast<const std::uint32_t*>(&failure->code), __ATOMIC_RELAXED,
                          __HIP_MEMORY_SCOPE_SYSTEM));
}

__device__ inline bool failed(const ExpertWireLines& view) {
    const auto own = failure_code(view.failure), peer = failure_code(view.peer_failure);
    return own != ExpertWireError::None || peer != ExpertWireError::None;
}

__device__ inline void fail(const ExpertWireLines& view, ExpertDecodeRing ring, std::uint32_t layer,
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
__device__ inline void fail(const ExpertMailboxView& view, std::uint32_t layer,
                            ExpertWireError code) {
    fail(view, view.ring, layer, code);
}

__device__ inline bool cancelled(const ExpertWireLines& view, std::uint64_t sequence) {
    const auto cancel = relaxed(&view.cancellation->sequence);
    return (cancel == sequence) | failed(view);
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
__device__ inline void copy_units(CopyUnit* __restrict__ destination,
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
__device__ inline void copy_rows(void* destination, const void* source, std::uint32_t bytes) {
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
constexpr std::uint32_t kImportBatch = kImportTokens * kExpertActivationBytes / 16 / kImportThreads;
static_assert(std::size_t{kImportBatch} * kImportThreads * 16 ==
              kImportTokens * kExpertActivationBytes);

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
inline constexpr std::uint32_t kRouteUnitsPerThread =
    (kExpertMailboxMaxTokens * 4 * kExpertMailboxMaxRoutes / 16 + kImportThreads - 1) /
    kImportThreads;

// The route-plane CTA's copy of compact tokens [0, n), n <= kExpertMailboxMaxTokens, with
// `plane_bytes` = 4 routes bytes per token: thread i loads units i + k kImportThreads
// (k < kRouteUnitsPerThread) of both planes before storing any, so the two planes cost one mapped
// round trip. A plane of n rows that is not a multiple of 16 bytes leaves a tail of one to three
// U32 words, which threads 0-2 copy. Bases are 16-byte aligned.
__device__ inline void copy_route_planes(void* ids, void* weights, const void* id_source,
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

__device__ inline RequestWord classify_request(std::uint64_t word, std::uint32_t layer,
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
__device__ inline std::uint64_t acquire_request(const ExpertMailboxView& view, std::uint32_t layer,
                                                std::uint32_t* count, std::uint64_t* publication,
                                                std::uint32_t tokens, ImportWaitTicks waits) {
    // Taken before the ingress reads, so their mapped round trip counts toward this import's wait
    // (import_start) and its deadline.
    const auto start                 = static_cast<std::uint64_t>(wall_clock64());
    auto* const header               = view.slots[layer].request;
    const std::uint64_t sequence     = view.control->sequence;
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
            const std::uint32_t packet =
                expert_packet_tokens(view.ring, round_tokens, first_tokens);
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
        if (static_cast<std::uint64_t>(wall_clock64()) - start >= waits.request) {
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
                if (static_cast<std::uint64_t>(wall_clock64()) - seal_start >= waits.seal) {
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
    const auto word =
        n ? expert_decode_word(sequence, layer,
                               compact == 0 ? ExpertDecodeStatus::Skip : ExpertDecodeStatus::Work,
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
__device__ inline std::uint32_t await_import_leader(const ExpertMailboxView& view,
                                                    std::uint32_t layer) {
    const std::uint64_t sequence = view.control->sequence;
    const auto* flag             = &view.import_flags[layer];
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
__device__ inline std::uint32_t observe_request(const ExpertMailboxView& view, std::uint32_t layer,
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
            const std::uint32_t packet =
                expert_packet_tokens(view.ring, round_tokens, first_tokens);
            return classify_request(seen, layer, tokens, packet) == RequestWord::Valid
                       ? expert_decode_compact(seen)
                       : 0;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

// Hand the acquired packet to the readers within each workgroup.
template <ExpertImportRoute Route>
__device__ inline std::uint32_t import_count(const ExpertMailboxView& view, std::uint32_t layer,
                                             std::uint32_t* count, std::uint64_t* publication,
                                             std::uint32_t tokens, ImportWaitTicks waits) {
    __shared__ std::uint32_t n;
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            const auto word =
                acquire_request<Route>(view, layer, count, publication, tokens, waits);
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
    return n;
}

// An import CTA with kImportThreads copies up to kImportTokens rows from its acquired packet.
__device__ inline void import_codes(const ExpertMailboxSlot& slot, std::byte* x,
                                    std::uint32_t first, std::uint32_t rows) {
    const auto offset = static_cast<std::size_t>(first) * kExpertActivationBytes;
    copy_rows<kImportThreads, kImportBatch>(
        x + offset, static_cast<const std::byte*>(slot.activations) + offset,
        rows * kExpertActivationBytes);
}
} // namespace ninfer::mailbox_hip
