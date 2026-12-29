#include "targets/qwen4/impl/runtime/expert_helper_device.h"

#include "ninfer/ops/moe_helper_experts.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <exception>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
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
    const auto* record = reinterpret_cast<const std::uint64_t*>(entry & ~std::uint64_t{255});
    std::uint64_t sum  = 0;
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
        if (static_cast<int>(threadIdx.x) < half) { partial[threadIdx.x] += partial[threadIdx.x + half]; }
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

void launch_bank_record_checksum(const std::uint64_t* table, std::int32_t code, std::size_t bytes,
                                 std::uint64_t* out, const HipStream& stream) {
    if (table == nullptr || out == nullptr || code < 0 || code >= 48 * 512 || bytes == 0 ||
        bytes % 8 != 0) {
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

void write_expert_bank_entry(std::uint64_t* table, std::int32_t code, std::uint64_t entry,
                             const HipStream& stream) {
    if (table == nullptr || code < 0 || code >= 48 * 512) {
        throw std::invalid_argument("bank entry write needs the table and a record code");
    }
    stream.bind();
    write_bank_entry<<<1, 1, 0, static_cast<hipStream_t>(stream.get())>>>(table, code, entry);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) {
        throw HipError(std::string("expert helper bank entry launch: ") + hipGetErrorString(status));
    }
}

struct ExpertHelperExecution::Impl {
    const HipStream& stream;
    const HipStream& response_stream;
    std::uint32_t capacity;
    // Import staging: request planes, the compact count and the response publication value.
    HipBuffer x, ids, weights, count, publication;
    ops::MoeHelperExpertsWorkspace workspace;
    // Prefill import and compute share staging and workspace on the fixed stream. The response
    // stream reads the BF16 output and count for each ring entry while the next packet computes.
    ExpertPrefillView prefill;
    std::array<ExpertHelperBank, 48> banks;
    std::uint32_t prefill_capacity;
    HipBuffer prefill_x, prefill_scales, prefill_ids, prefill_weights;
    HipBuffer prefill_y, prefill_counts;
    ops::MoeHelperExpertsWorkspace prefill_workspace;
    std::array<HipEvent, kHelperPrefillEntries> computed, exported;
    HipEvent completion;
    bool pending = false;
    // Keyed by (T, F): the round's columns and its first half's (0: unsplit).
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::unique_ptr<HipGraph>> graphs;

    // The helper Op over `tokens` columns of the decode staging, into ring slot `layer`'s
    // payload, with the compact count read from `compact_tokens` on the device.
    void enqueue_experts(const ExpertMailboxView& ring, std::uint32_t layer, std::uint32_t tokens,
                         const std::int32_t* compact_tokens,
                         const ops::MoeHelperCompletionSignal& signal) {
        const auto& bank = banks[layer];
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
            workspace, static_cast<hipStream_t>(stream.get()));
    }

    // The helper Op over one prefill request of up to max_tokens columns from the prefill
    // staging into `result`, with the compact count read from `compact_tokens` on the device.
    void enqueue_prefill_experts(std::uint32_t layer, std::uint32_t max_tokens, bool a8,
                                 const std::uint32_t* compact_tokens, void* result) {
        const auto& bank = banks[layer];
        ops::moe_helper_experts(
            ops::MoeHelperExpertsArgs{
                .tokens     = reinterpret_cast<const std::int32_t*>(compact_tokens),
                // The grouped route serves max_tokens above 48; a shorter request still fits it.
                .max_tokens = static_cast<std::int32_t>(
                    std::max<std::uint32_t>(max_tokens, ops::kMoeHelperPersistentMaxTokens + 1)),
                .activation = a8 ? ops::MoeHelperActivationProfile::A8
                                 : ops::MoeHelperActivationProfile::A16,
                .x          = a8 ? nullptr : static_cast<const std::uint16_t*>(prefill_x.data()),
                .x_e4m3     = a8 ? ops::MoeHelperE4m3Rows{
                                       .codes  = static_cast<const std::uint8_t*>(prefill_x.data()),
                                       .scales = static_cast<const float*>(prefill_scales.data())}
                                 : ops::MoeHelperE4m3Rows{},
                .routes     = {.experts = static_cast<const std::int32_t*>(prefill_ids.data()),
                               .weights = static_cast<const float*>(prefill_weights.data())},
                .bank       = {.expert_table  = bank.records,
                               .matrix_scales = bank.matrix_scales,
                               .f3_books      = bank.f3_books},
                .y          = result,
                .output_dtype = ops::MoeHelperOutputDtype::Bf16},
            prefill_workspace, static_cast<hipStream_t>(stream.get()));
    }

    // A round graph is the layer programs in publication order, then the round-end stamp.
    // One layer's program for the `tokens`-column packet on `ring`: the import kernel (acquiring
    // the request and staging the response) and the helper Op, which writes the response payload
    // in place through the ring's HIP alias. On the persistent route (T <= 48) the Op publishes
    // the response word as its completion signal; a wider call takes no signal, so a
    // one-thread publish kernel follows it in stream order. Staging, count, publication and
    // workspace are reused by the next program in stream order.
    void enqueue_layer(const ExpertMailboxView& ring, std::uint32_t layer, std::uint32_t tokens) {
        const bool signalled =
            tokens <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens);
        const auto* staged   = static_cast<const std::uint64_t*>(publication.data());
        auto* const word = &ring.slots[layer].response->word;
        const ops::MoeHelperCompletionSignal signal =
            signalled ? ops::MoeHelperCompletionSignal{.flag = word, .value = staged}
                      : ops::MoeHelperCompletionSignal{};
        expert_mailbox_hip_import(ring, layer, x.data(), nullptr, ids.data(), weights.data(),
                                  static_cast<std::uint32_t*>(count.data()),
                                  static_cast<std::uint64_t*>(publication.data()), tokens, stream);
        enqueue_experts(ring, layer, tokens, static_cast<const std::int32_t*>(count.data()),
                        signal);
        if (!signalled) { expert_mailbox_hip_publish(ring, layer, staged, tokens, stream); }
    }

    // Executes, before the owner measures its reserve, every helper Op kernel that service can
    // dispatch, so that measurement includes the runtime's first-execution allocations: the
    // hardware queue's scratch, which the runtime grows on the first dispatch whose private segment
    // and grid need more than the queue holds, and the lazily loaded code objects. A dispatch in
    // service would otherwise allocate that memory after the bank filled the device, and its
    // failure would poison the Engine. Each decode packet width the graphs use and the widest
    // prefill request of both activation profiles run once on `stream`, the queue that serves
    // them; the Op's kernel selection and grids depend only on max_tokens and the profile, so a
    // zero compact count (N = 0) executes the same kernels at the same grids without reading a
    // route, record or activation or writing an output row, and leaves the workspaces zeroed.
    // The mailbox import, store-partial and prefill export kernels ran during the startup nonce
    // and the export warm-up; the publish, round-end and prefill import kernels share their code
    // object and are single-thread launches. The instantiated graphs are already uploaded.
    void warm_up_kernels(ExpertMailboxView mailbox, const std::set<std::uint32_t>& packet_tokens) {
        const auto* zero_decode = static_cast<const std::int32_t*>(count.data());
        const auto* zero_prefill = static_cast<const std::uint32_t*>(prefill_counts.data());
        for (const std::uint32_t tokens : packet_tokens) {
            enqueue_experts(mailbox, 0, tokens, zero_decode, {});
        }
        for (const bool a8 : {false, true}) {
            enqueue_prefill_experts(0, prefill_capacity, a8, zero_prefill, prefill_y.data());
        }
        stream.synchronize();
    }

    Impl(ExpertMailboxView mailbox, std::optional<ExpertMailboxView> split,
         ExpertPrefillView prefill_view, const std::array<ExpertHelperBank, 48>& bank_table,
         std::int32_t lanes, std::int32_t round_width, HelperPipeline pipeline,
         const HipStream& queue, const HipStream& response_queue)
        : stream(queue), response_stream(response_queue), capacity(mailbox.capacity),
          x(std::size_t{capacity} * kHelperGeometry.activation_bytes),
          ids(static_cast<std::size_t>(capacity) * 40),
          weights(static_cast<std::size_t>(capacity) * 40), count(sizeof(std::int32_t)),
          publication(sizeof(std::uint64_t)),
          workspace(ops::kFlashNextMoe, static_cast<std::int32_t>(capacity)),
          prefill(prefill_view), banks(bank_table), prefill_capacity(prefill_view.ring.tokens),
          prefill_x(std::size_t{prefill_capacity} * kHelperGeometry.activation_bytes),
          prefill_scales(std::size_t{prefill_capacity} * kHelperGeometry.prefill_a8.scale_bytes),
          prefill_ids(std::size_t{prefill_capacity} * expert_route_plane_bytes(kHelperGeometry)),
          prefill_weights(std::size_t{prefill_capacity} *
                          expert_route_plane_bytes(kHelperGeometry)),
          prefill_y(kHelperPrefillEntries * std::size_t{prefill_capacity} *
                    kHelperGeometry.result_bytes),
          prefill_counts(kHelperPrefillEntries * sizeof(std::uint32_t)),
          prefill_workspace(ops::kFlashNextMoe, static_cast<std::int32_t>(prefill_capacity)) {
        try {
            for (auto* p : {&x, &ids, &weights, &count, &publication, &prefill_x, &prefill_scales,
                            &prefill_ids, &prefill_weights, &prefill_y}) {
                hip_zero(p->data(), p->size(), stream);
            }
            // Prime the events, mapped D2H and export kernel before measuring the reserve.
            // No prefill round is active: these dummy response tickets use the idle control
            // sequence, which is older than the sequence of any subsequently begun round.
            for (std::uint32_t slot = 0; slot < kHelperPrefillEntries; ++slot) {
                computed[slot].record(stream);
                computed[slot].wait(response_stream);
                auto* count_slot = static_cast<std::uint32_t*>(prefill_counts.data()) + slot;
                hip_zero(count_slot, sizeof(*count_slot), response_stream);
                const auto* result = static_cast<const std::byte*>(prefill_y.data()) +
                                     slot * std::size_t{prefill_capacity} *
                                         kHelperGeometry.result_bytes;
                expert_mailbox_hip_prefill_export(
                    prefill, ExpertPrefillShape{.request = slot, .layer = 0, .tokens = 1,
                                               .form = expert_prefill_a16(kHelperGeometry)},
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
                for (std::uint32_t layer = 0; layer < 48; ++layer) {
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
            warm_up_kernels(mailbox, packet_tokens);
        } catch (...) {
            try {
                stream.synchronize();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

ExpertHelperExecution::ExpertHelperExecution(ExpertMailboxView mailbox,
                                             std::optional<ExpertMailboxView> split,
                                             ExpertPrefillView prefill,
                                             const std::array<ExpertHelperBank, 48>& banks,
                                             std::int32_t lanes, std::int32_t round_width,
                                             HelperPipeline pipeline, const HipStream& stream,
                                             const HipStream& prefill_response_stream) {
    if (lanes < 1 || round_width < 1 ||
        mailbox.capacity != static_cast<std::uint32_t>(lanes * round_width) ||
        mailbox.capacity > kExpertMailboxMaxTokens) {
        throw std::invalid_argument("expert helper graph capacity/lanes/round width");
    }
    if (prefill.ring.tokens <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens) ||
        prefill.ring.tokens > static_cast<std::uint32_t>(ops::kMoeHelperExpertsMaxTokens) ||
        prefill.ring.entries != kHelperPrefillEntries) {
        throw std::invalid_argument("expert helper prefill ring needs 49 to 4096 tokens and two "
                                    "entries");
    }
    impl_ = std::make_unique<Impl>(mailbox, split, prefill, banks, lanes, round_width, pipeline,
                                   stream, prefill_response_stream);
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

void ExpertHelperExecution::launch_prefill(const ExpertPrefillShape& shape) {
    if (shape.layer >= 48) { throw std::invalid_argument("expert helper prefill layer"); }
    const auto slot = shape.request % kHelperPrefillEntries;
    auto* const count = static_cast<std::uint32_t*>(impl_->prefill_counts.data()) + slot;
    auto* const result = static_cast<std::byte*>(impl_->prefill_y.data()) +
                         slot * std::size_t{impl_->prefill_capacity} * kHelperGeometry.result_bytes;
    // Reuse only after the previous export finished reading this slot, including on cancel.
    // The first lap needs no wait: the preceding round already drained both streams.
    if (shape.request >= kHelperPrefillEntries) { impl_->exported[slot].wait(impl_->stream); }
    expert_mailbox_hip_prefill_import(impl_->prefill, shape, impl_->prefill_x.data(),
                                      impl_->prefill_scales.data(), impl_->prefill_ids.data(),
                                      impl_->prefill_weights.data(), count, impl_->stream);
    impl_->enqueue_prefill_experts(shape.layer, shape.tokens, shape.form.scale_bytes != 0, count,
                                   result);
    impl_->computed[slot].record(impl_->stream);
    impl_->computed[slot].wait(impl_->response_stream);
    expert_mailbox_hip_prefill_export(impl_->prefill, shape, result, count, impl_->response_stream);
    impl_->exported[slot].record(impl_->response_stream);
}

void ExpertHelperExecution::seal_prefill_round() {
    if (impl_->pending) { throw std::logic_error("expert helper completion was not joined"); }
    impl_->completion.record(impl_->response_stream);
    impl_->pending = true;
}

std::size_t ExpertHelperExecution::device_bytes() const noexcept {
    std::size_t bytes = ops::MoeHelperExpertsWorkspace::device_bytes(
        ops::kFlashNextMoe, static_cast<std::int32_t>(impl_->capacity));
    for (const HipBuffer* buffer : {&impl_->x, &impl_->ids, &impl_->weights, &impl_->count,
                                    &impl_->publication}) {
        bytes += buffer->size();
    }
    return bytes + prefill_device_bytes();
}

std::size_t ExpertHelperExecution::prefill_device_bytes() const noexcept {
    return impl_->prefill_x.size() + impl_->prefill_scales.size() + impl_->prefill_ids.size() +
           impl_->prefill_weights.size() + impl_->prefill_y.size() + impl_->prefill_counts.size() +
           ops::MoeHelperExpertsWorkspace::device_bytes(
               ops::kFlashNextMoe, static_cast<std::int32_t>(impl_->prefill_capacity));
}

void ExpertHelperExecution::retire_joined_round() noexcept { impl_->pending = false; }

void ExpertHelperExecution::join() {
    if (impl_->pending) {
        impl_->completion.synchronize();
        impl_->pending = false;
    }
}
} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
