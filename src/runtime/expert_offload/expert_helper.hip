#include "runtime/expert_offload/expert_helper_device.h"

#include "ninfer/ops/iq_clamped_experts_helper.h"
#include "ninfer/ops/moe_helper_experts.h"
#include "ops/r9700/iq_clamped_experts_mailbox.h"
#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/prefill_profiler.h"
#include "runtime/expert_offload/round_geometry.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <exception>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime::expert_offload {
std::string_view expert_helper_toolchain() noexcept { return __clang_version__; }

namespace {

__global__ void write_bank_entry(std::uint64_t* table, std::int32_t code, std::uint64_t entry) {
    table[code] = entry;
}

// One thread polls the constant wall clock until `ticks` have passed, sleeping between polls.
__global__ void hold_kernel(std::uint64_t ticks) {
    const auto start = static_cast<std::uint64_t>(wall_clock64());
    while (static_cast<std::uint64_t>(wall_clock64()) - start < ticks) {
        __builtin_amdgcn_s_sleep(64);
    }
}

constexpr int kChecksumThreads = 256;

// One block of kChecksumThreads threads: thread t mixes the record's U64 words t, t + 256, ...
// exactly as expert_record_checksum does and keeps a wrapping sum; a shared-memory tree adds the
// 256 partial sums (one __syncthreads per level). The record is found through the bank table and
// read with non-temporal loads, as the expert kernels stream it. An empty entry yields 0.
__global__ void bank_record_checksum(const std::uint64_t* table, std::int32_t code,
                                     std::uint64_t words, std::uint64_t* out) {
    __shared__ std::uint64_t partial[kChecksumThreads];
    const std::uint64_t entry = table[code];
    const auto* record        = reinterpret_cast<const std::uint64_t*>(entry & ~std::uint64_t{255});
    std::uint64_t sum         = 0;
    if (entry != 0) {
        for (std::uint64_t i = threadIdx.x; i < words; i += kChecksumThreads) {
            std::uint64_t value = __builtin_nontemporal_load(record + i) ^ i;
            value               = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
            value               = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
            sum += value ^ (value >> 31);
        }
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (int half = kChecksumThreads / 2; half > 0; half /= 2) {
        if (static_cast<int>(threadIdx.x) < half) {
            partial[threadIdx.x] += partial[threadIdx.x + half];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { *out = partial[0]; }
}

} // namespace

void hold_stream(const HipStream& stream, std::uint64_t ticks) {
    stream.bind();
    hold_kernel<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(ticks);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        throw HipError(std::string("expert helper stream hold launch: ") +
                       hipGetErrorString(status));
    }
}

void launch_bank_record_checksum(const std::uint64_t* table, std::size_t entries, std::int32_t code,
                                 std::size_t bytes, std::uint64_t* out, const HipStream& stream) {
    if (table == nullptr || out == nullptr || code < 0 ||
        static_cast<std::size_t>(code) >= entries || bytes == 0 || bytes % 8 != 0) {
        throw std::invalid_argument("bank record checksum needs the table, a code and U64 bytes");
    }
    stream.bind();
    bank_record_checksum<<<1, kChecksumThreads, 0, static_cast<hipStream_t>(stream.get())>>>(
        table, code, bytes / 8, out);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        throw HipError(std::string("expert helper bank checksum launch: ") +
                       hipGetErrorString(status));
    }
}

void write_expert_bank_entry(std::uint64_t* table, std::size_t entries, std::int32_t code,
                             std::uint64_t entry, const HipStream& stream) {
    if (table == nullptr || code < 0 || static_cast<std::size_t>(code) >= entries) {
        throw std::invalid_argument("bank entry write needs the table and a record code");
    }
    stream.bind();
    write_bank_entry<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(table, code, entry);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        throw HipError(std::string("expert helper bank entry launch: ") +
                       hipGetErrorString(status));
    }
}

namespace {
// The decode and prefill packet widths at which the IQ helper Op selects distinct kernels or
// grids (its item cap is the width itself up to 8, then 8 up to 96, then 64), clipped to
// `capacity`: the widths warm-up runs so every kernel a call of up to `capacity` columns can
// dispatch has executed once.
std::set<std::uint32_t> iq_kernel_widths(std::uint32_t capacity) {
    std::set<std::uint32_t> widths;
    for (const std::uint32_t width : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 96U, 97U}) {
        if (width <= capacity) { widths.insert(width); }
    }
    widths.insert(capacity);
    return widths;
}
} // namespace

struct ExpertHelperExecution::Impl {
    const HipStream& stream;
    const HipStream& response_stream;
    ExpertMailboxGeometry geometry;
    std::uint32_t capacity;
    // Import staging: request planes (the scale plane holds at least one unit, so its address is
    // valid without one), the compact count and the response publication value.
    HipBuffer x, scales, ids, weights, count, publication;
    // The workspace of the family's helper Op; exactly one of each pair exists.
    std::unique_ptr<ops::MoeHelperExpertsWorkspace> moe_workspace, moe_prefill_workspace;
    std::unique_ptr<ops::IqClampedExpertsHelperWorkspace> iq_workspace, iq_prefill_workspace;
    // Prefill import and compute share staging and workspace on the fixed stream. The response
    // stream reads the BF16 output and count for each ring entry while the next packet computes.
    ExpertPrefillView prefill;
    ExpertHelperBanks banks;
    std::uint32_t prefill_capacity;
    HipBuffer prefill_x, prefill_scales, prefill_ids, prefill_weights;
    HipBuffer prefill_y, prefill_counts;
    std::array<HipEvent, kExpertPrefillRing> computed, exported;
    // Qualification only: the wire ticket associated with each recorded export event.
    std::array<std::optional<std::uint64_t>, kExpertPrefillRing> traced_export{};
    HipEvent completion;
    bool pending = false;
    // Keyed by (T, F): the round's columns and its first half's (0: unsplit).
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::unique_ptr<HipGraph>> graphs;

    [[nodiscard]] bool moe() const noexcept {
        return std::holds_alternative<std::vector<ExpertHelperBank>>(banks);
    }

    // Whether the helper Op publishes a decode response of `tokens` columns itself, as its
    // completion signal: the IQ Op at every width, the MoE Op on its persistent route (T <= 48).
    [[nodiscard]] bool signalled(std::uint32_t tokens) const noexcept {
        return !moe() || tokens <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens);
    }

    static ops::IqHelperExpertBank iq_bank(const IqHelperBank& bank,
                                           const IqHelperBank::Schedule& phase) {
        return {.records          = bank.records,
                .codecs           = phase.codecs,
                .width            = bank.width,
                .row_codecs       = phase.row_codecs,
                .slots            = phase.slots,
                .gate_up_eligible = phase.gate_up,
                .down_eligible    = phase.down};
    }

    // The helper Op over `tokens` columns of the decode staging, into ring slot `layer`'s
    // payload, with the compact count read from `compact_tokens` on the device.
    void enqueue_experts(const ExpertMailboxView& ring, std::uint32_t layer, std::uint32_t tokens,
                         const std::int32_t* compact_tokens,
                         const ops::MoeHelperCompletionSignal& signal) {
        static_assert(sizeof(ExpertDecodeResult) == 2);
        const auto queue = static_cast<hipStream_t>(stream.get());
        if (moe()) {
            const auto& bank = std::get<std::vector<ExpertHelperBank>>(banks)[layer];
            ops::moe_helper_experts(
                ops::MoeHelperExpertsArgs{
                    .tokens       = compact_tokens,
                    .max_tokens   = static_cast<std::int32_t>(tokens),
                    .x            = static_cast<const std::uint16_t*>(x.data()),
                    .routes       = {.experts = static_cast<const std::int32_t*>(ids.data()),
                                     .weights = static_cast<const float*>(weights.data())},
                    .bank         = {.expert_table  = bank.records,
                                     .matrix_scales = bank.matrix_scales,
                                     .f3_books      = bank.f3_books},
                    .y            = ring.slots[layer].partial,
                    .output_dtype = ops::MoeHelperOutputDtype::Bf16,
                    .completion   = signal},
                *moe_workspace, queue);
            return;
        }
        const auto& bank = std::get<std::vector<IqHelperBank>>(banks)[layer];
        ops::iq_clamped_experts_helper(
            ops::IqClampedExpertsHelperArgs{
                .tokens     = compact_tokens,
                .max_tokens = static_cast<std::int32_t>(tokens),
                .x          = {.codes  = static_cast<const std::int8_t*>(x.data()),
                               .scales = static_cast<const float*>(scales.data())},
                .routes     = {.experts = static_cast<const std::int32_t*>(ids.data()),
                               .weights = static_cast<const float*>(weights.data())},
                .bank       = iq_bank(bank, bank.decode),
                .y          = static_cast<std::uint16_t*>(ring.slots[layer].partial),
                .completion = signal},
            *iq_workspace, queue);
    }

    // The helper Op over one prefill request of up to max_tokens columns from the prefill
    // staging into `result`, with the compact count read from `compact_tokens` on the device.
    void enqueue_prefill_experts(std::uint32_t layer, std::uint32_t max_tokens, bool a8,
                                 const std::uint32_t* compact_tokens, void* result) {
        const auto queue = static_cast<hipStream_t>(stream.get());
        if (!moe()) {
            const auto& bank = std::get<std::vector<IqHelperBank>>(banks)[layer];
            ops::iq_clamped_experts_helper(
                ops::IqClampedExpertsHelperArgs{
                    .tokens     = reinterpret_cast<const std::int32_t*>(compact_tokens),
                    .max_tokens = static_cast<std::int32_t>(max_tokens),
                    .x          = {.codes  = static_cast<const std::int8_t*>(prefill_x.data()),
                                   .scales = static_cast<const float*>(prefill_scales.data())},
                    .routes     = {.experts = static_cast<const std::int32_t*>(prefill_ids.data()),
                                   .weights = static_cast<const float*>(prefill_weights.data())},
                    .bank       = iq_bank(bank, bank.prefill),
                    .y          = static_cast<std::uint16_t*>(result)},
                *iq_prefill_workspace, queue);
            return;
        }
        const auto& bank = std::get<std::vector<ExpertHelperBank>>(banks)[layer];
        ops::moe_helper_experts(
            ops::MoeHelperExpertsArgs{
                .tokens = reinterpret_cast<const std::int32_t*>(compact_tokens),
                // The grouped route serves max_tokens above 48; a shorter request still fits it.
                .max_tokens = static_cast<std::int32_t>(
                    std::max<std::uint32_t>(max_tokens, ops::kMoeHelperPersistentMaxTokens + 1)),
                .activation =
                    a8 ? ops::MoeHelperActivationProfile::A8 : ops::MoeHelperActivationProfile::A16,
                .x      = a8 ? nullptr : static_cast<const std::uint16_t*>(prefill_x.data()),
                .x_e4m3 = a8 ? ops::MoeHelperE4m3Rows{.codes = static_cast<const std::uint8_t*>(
                                                          prefill_x.data()),
                                                      .scales = static_cast<const float*>(
                                                          prefill_scales.data())}
                             : ops::MoeHelperE4m3Rows{},
                .routes = {.experts = static_cast<const std::int32_t*>(prefill_ids.data()),
                           .weights = static_cast<const float*>(prefill_weights.data())},
                .bank   = {.expert_table  = bank.records,
                           .matrix_scales = bank.matrix_scales,
                           .f3_books      = bank.f3_books},
                .y      = result,
                .output_dtype = ops::MoeHelperOutputDtype::Bf16},
            *moe_prefill_workspace, queue);
    }

    void enqueue_mapped_iq(const ExpertMailboxView& ring, std::uint32_t layer, std::uint32_t tokens,
                           std::uint32_t bank_layer) {
        const auto& bank = std::get<std::vector<IqHelperBank>>(banks)[bank_layer];
        ops::iq_clamped_experts_mailbox(
            ring, layer, tokens,
            {.codes       = static_cast<std::int8_t*>(x.data()),
             .ids         = static_cast<std::int32_t*>(ids.data()),
             .weights     = static_cast<float*>(weights.data()),
             .count       = static_cast<std::uint32_t*>(count.data()),
             .publication = static_cast<std::uint64_t*>(publication.data())},
            iq_bank(bank, bank.decode), *iq_workspace, stream);
    }

    // A round graph is the layer programs in publication order, then the round-end stamp.
    // One layer's program for the `tokens`-column packet on `ring`: the import kernel (acquiring
    // the request and staging the response) and the helper Op, which writes the response payload
    // in place through the ring's HIP alias. When the Op takes a completion signal (signalled) it
    // publishes the response word itself; otherwise (the MoE Op above 48 columns) a one-thread
    // publish kernel follows it in stream order. Staging, count, publication and workspace are
    // reused by the next program in stream order.
    void enqueue_layer(const ExpertMailboxView& ring, std::uint32_t layer, std::uint32_t tokens) {
        if (!moe() && tokens < kExpertMailboxDmaTokens) {
            enqueue_mapped_iq(ring, layer, tokens, layer);
            return;
        }
        const bool signal  = signalled(tokens);
        const auto* staged = static_cast<const std::uint64_t*>(publication.data());
        auto* const word   = &ring.slots[layer].response->word;
        const ops::MoeHelperCompletionSignal published =
            signal ? ops::MoeHelperCompletionSignal{.flag = word, .value = staged}
                   : ops::MoeHelperCompletionSignal{};
        expert_mailbox_hip_import(ring, layer, x.data(), scales.data(), ids.data(), weights.data(),
                                  static_cast<std::uint32_t*>(count.data()),
                                  static_cast<std::uint64_t*>(publication.data()), tokens, stream);
        enqueue_experts(ring, layer, tokens, static_cast<const std::int32_t*>(count.data()),
                        published);
        if (!signal) { expert_mailbox_hip_publish(ring, layer, staged, tokens, stream); }
    }

    // Prime the fused kernel on the largest mapped grid without touching the live mailbox.
    // A valid Skip executes the same dispatch without requiring a publisher or any payload.
    void warm_up_mapped_iq(const ExpertMailboxView& live, std::uint32_t tokens,
                           std::uint32_t layer) {
        struct Packet {
            ExpertWireControl control;
            ExpertWireCancellation cancellation;
            ExpertWireFailure failure{.code = ExpertWireError::None, .side = ExpertWireSide::Hip};
            ExpertWireFailure peer_failure{.code = ExpertWireError::None,
                                           .side = ExpertWireSide::Cuda};
            ExpertDecodeHeader request, response;
            ExpertHipRoundTimes times;
            std::uint64_t import_flag;
        };

        constexpr std::uint64_t kSequence = 1;
        Packet idle{};
        idle.control      = {.sequence = kSequence, .tokens = tokens, .first_tokens = 0};
        idle.request.word = expert_decode_word(kSequence, 0, ExpertDecodeStatus::Skip, tokens, 0);
        HipBuffer buffer(sizeof(Packet));
        HipBuffer partial(std::size_t{tokens} * live.geometry.result_bytes);
        auto* const dummy = static_cast<Packet*>(buffer.data());
        ExpertMailboxView ring{};
        ring.control      = &dummy->control;
        ring.cancellation = &dummy->cancellation;
        ring.failure      = &dummy->failure;
        ring.peer_failure = &dummy->peer_failure;
        ring.slots[0]     = {
            .request = &dummy->request, .response = &dummy->response, .partial = partial.data()};
        ring.hip_times       = &dummy->times;
        ring.geometry        = live.geometry;
        ring.geometry.layers = 1;
        ring.capacity        = tokens;
        ring.ring            = ExpertDecodeRing::Primary;
        ring.import_flags    = &dummy->import_flag;
        ring.import_route    = live.import_route;
        try {
            hip_copy_to_device(dummy, &idle, sizeof(idle), stream);
            enqueue_mapped_iq(ring, 0, tokens, layer);
            stream.synchronize();
        } catch (...) {
            try {
                stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
    }

    // Executes, before the owner measures its reserve, every helper Op kernel that service can
    // dispatch, so that measurement includes the runtime's first-execution allocations: the
    // hardware queue's scratch, which the runtime grows on the first dispatch whose private segment
    // and grid need more than the queue holds, and the lazily loaded code objects. A dispatch in
    // service would otherwise allocate that memory after the bank filled the device, and its
    // failure would poison the Engine. The Op's kernel selection and grids depend only on
    // max_tokens, the activation profile (MoE) and the codec pair (IQ), so a zero compact count
    // (N = 0) executes the same kernels at the same grids without reading a route, record or
    // activation or writing an output row, and leaves the workspaces zeroed. MoE: each decode
    // packet width the graphs use and the widest prefill request of both activation profiles, on
    // layer 0 (every layer runs the same kernels). IQ: on one layer of every codec pair the banks
    // hold, each decode packet width and each width at which the Op changes kernels or grids
    // (iq_kernel_widths) up to the decode and prefill capacities. All run on `stream`, the queue
    // that serves them. The mailbox import, store-partial and prefill export kernels ran during
    // the startup nonce and the export warm-up; the fused IQ import runs on a private Skip packet.
    // The publish, round-end and prefill import kernels share a code object and are single-thread
    // launches. The instantiated graphs are already uploaded.
    void warm_up_kernels(ExpertMailboxView mailbox, const std::set<std::uint32_t>& packet_tokens,
                         bool mixed_envelope) {
        const auto* zero_decode  = static_cast<const std::int32_t*>(count.data());
        const auto* zero_prefill = static_cast<const std::uint32_t*>(prefill_counts.data());
        if (moe()) {
            for (const std::uint32_t tokens : packet_tokens) {
                enqueue_experts(mailbox, 0, tokens, zero_decode, {});
            }
            for (const bool a8 : {false, true}) {
                enqueue_prefill_experts(0, prefill_capacity, a8, zero_prefill, prefill_y.data());
            }
        } else {
            const auto first_dma = packet_tokens.lower_bound(kExpertMailboxDmaTokens);
            if (first_dma != packet_tokens.begin()) {
                warm_up_mapped_iq(mailbox, *std::prev(first_dma), 0);
            }
            std::set<std::uint32_t> decode = iq_kernel_widths(capacity);
            decode.insert(packet_tokens.begin(), packet_tokens.end());
            const std::set<std::uint32_t> prefill_widths = iq_kernel_widths(prefill_capacity);
            auto& layers    = std::get<std::vector<IqHelperBank>>(banks);
            const auto warm = [&](std::uint32_t layer) {
                for (const auto tokens : decode) {
                    enqueue_experts(mailbox, layer, tokens, zero_decode, {});
                }
                for (const auto tokens : prefill_widths) {
                    enqueue_prefill_experts(layer, tokens, true, zero_prefill, prefill_y.data());
                }
            };
            const auto clear_decode = [&] { hip_zero(count.data(), count.size(), stream); };
            using Codec             = ops::IqExpertCodec;
            std::set<std::pair<Codec, Codec>> pairs;
            for (std::uint32_t layer = 0; layer < layers.size(); ++layer) {
                const auto& bank  = layers[layer];
                const auto codecs = bank.decode.codecs;
                const bool mixed =
                    bank.decode.row_codecs != nullptr || bank.prefill.row_codecs != nullptr;
                if (!mixed && bank.prefill.codecs.gate_up == codecs.gate_up &&
                    bank.prefill.codecs.down == codecs.down &&
                    !pairs.insert({codecs.gate_up, codecs.down}).second) {
                    continue;
                }
                if (mixed && first_dma != packet_tokens.begin()) {
                    warm_up_mapped_iq(mailbox, *std::prev(first_dma), layer);
                    clear_decode();
                }
                warm(layer);
                // All envelope layers install the same maximal projection grids.
                if (mixed_envelope) { break; }
            }
            if (mixed_envelope) {
                // A final bank can keep a homogeneous schedule, whose projection kernels
                // (and down epilogue) are separate code objects from the mixed kernels.
                auto& representative = layers.front();
                const auto saved     = representative;
                for (std::size_t c = 0; c < ops::kIqExpertCodecCount; ++c) {
                    if (!ops::kIqExpertCodecs[c].helper) { continue; }
                    const auto codec       = static_cast<Codec>(c);
                    representative.decode  = {.codecs = {codec, codec}};
                    representative.prefill = representative.decode;
                    warm(0);
                }
                representative = saved;
            }
        }
        stream.synchronize();
    }

    Impl(ExpertMailboxView mailbox, std::optional<ExpertMailboxView> split,
         ExpertPrefillView prefill_view, const ExpertHelperBanks& bank_table, std::int32_t lanes,
         std::int32_t round_width, HelperPipeline pipeline, const HipStream& queue,
         const HipStream& response_queue, bool mixed_envelope)
        : stream(queue), response_stream(response_queue), geometry(mailbox.geometry),
          capacity(mailbox.capacity), x(capacity * kExpertActivationBytes),
          scales(std::max<std::size_t>(std::size_t{capacity} * geometry.scale_bytes, 16)),
          ids(capacity * expert_route_plane_bytes(geometry)),
          weights(capacity * expert_route_plane_bytes(geometry)), count(sizeof(std::int32_t)),
          publication(sizeof(std::uint64_t)), prefill(prefill_view), banks(bank_table),
          prefill_capacity(prefill_view.capacity),
          prefill_x(std::size_t{prefill_capacity} * kExpertActivationBytes),
          prefill_scales(std::size_t{prefill_capacity} * geometry.prefill_a8.scale_bytes),
          prefill_ids(std::size_t{prefill_capacity} * expert_route_plane_bytes(geometry)),
          prefill_weights(std::size_t{prefill_capacity} * expert_route_plane_bytes(geometry)),
          prefill_y(kExpertPrefillRing * std::size_t{prefill_capacity} * geometry.result_bytes),
          prefill_counts(kExpertPrefillRing * sizeof(std::uint32_t)) {
        if (moe()) {
            moe_workspace = std::make_unique<ops::MoeHelperExpertsWorkspace>(
                static_cast<std::int32_t>(capacity));
            moe_prefill_workspace = std::make_unique<ops::MoeHelperExpertsWorkspace>(
                static_cast<std::int32_t>(prefill_capacity));
        } else {
            if (mixed_envelope) { ops::validate_iq_mixed_import(mailbox.import_route, capacity); }
            const auto& layers  = std::get<std::vector<IqHelperBank>>(banks);
            const auto schedule = [&](auto phase) {
                return std::ranges::any_of(
                           layers,
                           [&](const auto& bank) { return (bank.*phase).row_codecs != nullptr; })
                           ? ops::IqExpertSchedule::Mixed
                           : ops::IqExpertSchedule::Homogeneous;
            };
            iq_workspace = std::make_unique<ops::IqClampedExpertsHelperWorkspace>(
                static_cast<std::int32_t>(capacity), schedule(&IqHelperBank::decode));
            iq_prefill_workspace = std::make_unique<ops::IqClampedExpertsHelperWorkspace>(
                static_cast<std::int32_t>(prefill_capacity), schedule(&IqHelperBank::prefill));
        }
        try {
            for (auto* p : {&x, &scales, &ids, &weights, &count, &publication, &prefill_x,
                            &prefill_scales, &prefill_ids, &prefill_weights, &prefill_y}) {
                hip_zero(p->data(), p->size(), stream);
            }
            // Prime the events, mapped D2H and export kernel before measuring the reserve.
            // No prefill round is active: these dummy response tickets use the idle control
            // sequence, which is older than the sequence of any subsequently begun round.
            for (std::uint32_t slot = 0; slot < kExpertPrefillRing; ++slot) {
                computed[slot].record(stream);
                computed[slot].wait(response_stream);
                auto* count_slot = static_cast<std::uint32_t*>(prefill_counts.data()) + slot;
                hip_zero(count_slot, sizeof(*count_slot), response_stream);
                const auto* result = static_cast<const std::byte*>(prefill_y.data()) +
                                     slot * std::size_t{prefill_capacity} * geometry.result_bytes;
                expert_mailbox_hip_prefill_export(
                    prefill,
                    ExpertPrefillShape{
                        .request = slot, .layer = 0, .tokens = 1, .form = geometry.prefill_a8},
                    result, count_slot, response_stream);
                exported[slot].record(response_stream);
                exported[slot].wait(stream);
            }
            stream.synchronize();
            response_stream.synchronize();
        } catch (...) {
            try {
                stream.synchronize();
                response_stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
        std::set<std::pair<std::uint32_t, std::uint32_t>> shapes;
        for (std::int32_t width = 1; width <= round_width; ++width) {
            for (std::int32_t batch = 1; batch <= lanes; ++batch) {
                const auto t = static_cast<std::uint32_t>(batch * width);
                shapes.insert({t, 0});
                if (helper_round_pipelined(pipeline, batch, width)) {
                    const auto first =
                        static_cast<std::uint32_t>(helper_first_half_rows(batch) * width);
                    if (!split || t - first > split->capacity) {
                        throw std::invalid_argument("expert helper split ring missing or narrower "
                                                    "than a pipelined round's second half");
                    }
                    shapes.insert({t, first});
                }
            }
        }
        // Graph uploads and warm-up kernels are asynchronous on the stream; an unwind joins them
        // before destroying an executable or workspace they use.
        try {
            std::set<std::uint32_t> packet_tokens;
            for (const auto& [t, first] : shapes) {
                packet_tokens.insert(first == 0 ? t : first);
                if (first != 0) { packet_tokens.insert(t - first); }
                auto graph = std::make_unique<HipGraph>(stream);
                for (std::uint32_t layer = 0; layer < geometry.layers; ++layer) {
                    if (first == 0) {
                        enqueue_layer(mailbox, layer, t);
                    } else {
                        enqueue_layer(mailbox, layer, first);
                        enqueue_layer(*split, layer, t - first);
                    }
                }
                expert_mailbox_hip_round_end(mailbox, stream);
                graph->instantiate();
                graphs.emplace(std::pair{t, first}, std::move(graph));
            }
            warm_up_kernels(mailbox, packet_tokens, mixed_envelope);
        } catch (...) {
            try {
                stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

ExpertHelperExecution::ExpertHelperExecution(
    ExpertMailboxView mailbox, std::optional<ExpertMailboxView> split, ExpertPrefillView prefill,
    const ExpertHelperBanks& banks, std::int32_t lanes, std::int32_t round_width,
    HelperPipeline pipeline, const HipStream& stream, const HipStream& prefill_response_stream,
    bool mixed_envelope) {
    const bool moe = std::holds_alternative<std::vector<ExpertHelperBank>>(banks);
    const auto max_lanes =
        moe ? kExpertRoundMaxRows : static_cast<std::int32_t>(kMaximumConcurrency);
    if (lanes < 1 || lanes > max_lanes || round_width < 1 || round_width > kExpertRoundMaxWidth ||
        mailbox.capacity != static_cast<std::uint32_t>(lanes * round_width) ||
        mailbox.capacity > kExpertMailboxMaxTokens) {
        throw std::invalid_argument("expert helper graph capacity/lanes/round width");
    }
    const std::size_t layers = moe ? std::get<std::vector<ExpertHelperBank>>(banks).size()
                                   : std::get<std::vector<IqHelperBank>>(banks).size();
    if (layers != mailbox.geometry.layers) {
        throw std::invalid_argument("expert helper banks must cover every geometry layer");
    }
    const std::uint32_t min_prefill =
        moe ? static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens) + 1 : 1;
    const std::uint32_t max_prefill =
        static_cast<std::uint32_t>(moe ? ops::kMoeHelperExpertsMaxTokens : ops::kIqHelperMaxTokens);
    if (prefill.capacity < min_prefill || prefill.capacity > max_prefill) {
        throw std::invalid_argument("expert helper prefill capacity outside the helper Op's range");
    }
    if (!moe && pipeline == HelperPipeline::Enabled) {
        throw std::invalid_argument("expert helper pipelined rounds serve the MoE family only");
    }
    impl_ = std::make_unique<Impl>(mailbox, split, prefill, banks, lanes, round_width, pipeline,
                                   stream, prefill_response_stream, mixed_envelope);
}

ExpertHelperExecution::~ExpertHelperExecution() {
    try {
        impl_->stream.synchronize();
        impl_->response_stream.synchronize();
    } catch (...) { std::terminate(); }
}

void ExpertHelperExecution::launch(std::uint32_t tokens, std::uint32_t first_tokens) {
    if (impl_->pending) { throw std::logic_error("expert helper graph completion was not joined"); }
    const auto found = impl_->graphs.find({tokens, first_tokens});
    if (found == impl_->graphs.end()) {
        throw std::invalid_argument("expert helper round shape was not instantiated");
    }
    found->second->launch(impl_->stream);
    impl_->completion.record(impl_->stream);
    impl_->pending = true;
}

bool ExpertHelperExecution::mixed_prefill(std::uint32_t layer) const {
    const auto* banks = std::get_if<std::vector<IqHelperBank>>(&impl_->banks);
    return banks != nullptr && banks->at(layer).prefill.row_codecs != nullptr;
}

void ExpertHelperExecution::launch_prefill(const ExpertPrefillShape& shape, std::uint64_t round,
                                           PrefillDmaTrace* trace) {
    if (shape.layer >= impl_->geometry.layers) {
        throw std::invalid_argument("expert helper prefill layer");
    }
    const auto slot    = shape.request % kExpertPrefillRing;
    auto* const count  = static_cast<std::uint32_t*>(impl_->prefill_counts.data()) + slot;
    auto* const result = static_cast<std::byte*>(impl_->prefill_y.data()) +
                         slot * std::size_t{impl_->prefill_capacity} * impl_->geometry.result_bytes;
    // Reuse only after the previous export finished reading this slot, including on cancel.
    // The first lap needs no wait: the preceding round already drained both streams.
    const bool reuse  = shape.request >= kExpertPrefillRing;
    auto& exported    = impl_->exported[slot];
    auto& computed    = impl_->computed[slot];
    const auto tagged = [&](const HipStream& stream, const char* label, auto&& submit) {
        if (trace != nullptr && PrefillProfiler::enabled()) {
            PrefillProfiler::get().range(stream, expert_prefill_ticket(round, shape.request), label,
                                         submit);
        } else {
            submit();
        }
    };
    if (reuse) {
        tagged(impl_->stream, "wait", [&] { exported.wait(impl_->stream); });
    }
    // Sample the predecessor's trailing event before re-recording it. This does not distinguish
    // the payload DMA from the subsequent header publication and event marker.
    const bool prior_export_pending = trace != nullptr && reuse && !exported.ready();
    expert_mailbox_hip_prefill_import(impl_->prefill, shape, impl_->prefill_x.data(),
                                      impl_->prefill_scales.data(), impl_->prefill_ids.data(),
                                      impl_->prefill_weights.data(), count, impl_->stream);
    tagged(impl_->stream, "compute", [&] {
        impl_->enqueue_prefill_experts(shape.layer, shape.tokens, shape.form.scale_bytes != 0,
                                       count, result);
    });
    computed.record(impl_->stream);
    computed.wait(impl_->response_stream);
    tagged(impl_->response_stream, "export", [&] {
        expert_mailbox_hip_prefill_export(impl_->prefill, shape, result, count,
                                          impl_->response_stream);
    });
    exported.record(impl_->response_stream);
    if (trace != nullptr) {
        auto& exported_ticket = impl_->traced_export[slot];
        *trace                = {.round                = round,
                                 .shape                = shape,
                                 .slot                 = slot,
                                 .waits_for_export     = reuse ? exported_ticket : std::nullopt,
                                 .compute_stream       = impl_->stream.get(),
                                 .response_stream      = impl_->response_stream.get(),
                                 .computed_event       = &computed,
                                 .exported_event       = &exported,
                                 .mixed                = mixed_prefill(shape.layer),
                                 .prior_export_pending = prior_export_pending,
                                 .executed_records     = {}};
        exported_ticket       = expert_prefill_ticket(round, shape.request);
    }
}

void ExpertHelperExecution::seal_prefill_round() {
    if (impl_->pending) { throw std::logic_error("expert helper completion was not joined"); }
    impl_->completion.record(impl_->response_stream);
    impl_->pending = true;
}

namespace {
std::size_t helper_workspace_bytes(const ops::MoeHelperExpertsWorkspace* moe,
                                   const ops::IqClampedExpertsHelperWorkspace* iq) {
    return moe ? ops::MoeHelperExpertsWorkspace::device_bytes(moe->max_tokens())
               : ops::IqClampedExpertsHelperWorkspace::device_bytes(iq->max_tokens(),
                                                                    iq->schedule());
}
} // namespace

std::size_t ExpertHelperExecution::device_bytes() const noexcept {
    std::size_t bytes =
        helper_workspace_bytes(impl_->moe_workspace.get(), impl_->iq_workspace.get());
    for (const HipBuffer* buffer : {&impl_->x, &impl_->scales, &impl_->ids, &impl_->weights,
                                    &impl_->count, &impl_->publication}) {
        bytes += buffer->size();
    }
    return bytes + prefill_device_bytes();
}

std::size_t ExpertHelperExecution::prefill_device_bytes() const noexcept {
    return impl_->prefill_x.size() + impl_->prefill_scales.size() + impl_->prefill_ids.size() +
           impl_->prefill_weights.size() + impl_->prefill_y.size() + impl_->prefill_counts.size() +
           helper_workspace_bytes(impl_->moe_prefill_workspace.get(),
                                  impl_->iq_prefill_workspace.get());
}

void ExpertHelperExecution::retire_joined_round() noexcept { impl_->pending = false; }

const IqHelperBank& ExpertHelperExecution::iq_decode_bank(std::uint32_t layer) const {
    return std::get<std::vector<IqHelperBank>>(impl_->banks).at(layer);
}

void ExpertHelperExecution::join() {
    if (impl_->pending) {
        impl_->completion.synchronize();
        impl_->pending = false;
    }
}
} // namespace ninfer::runtime::expert_offload
