#include "runtime/expert_helper_device.h"

#include "ninfer/ops/moe_helper_experts.h"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::qwen3_8_flash_next {
std::string_view expert_helper_toolchain() noexcept { return __clang_version__; }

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
    std::array<HipEvent, kExpertPrefillRing> computed, exported;
    HipEvent completion;
    bool pending = false;
    // Keyed by (T, F): the round's columns and its first half's (0: unsplit).
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::unique_ptr<HipGraph>> graphs;

    // One layer's program for the `tokens`-column packet on `ring`: the import kernel (acquiring
    // the request and staging the response) and the helper Op, which writes the response payload
    // in place through the ring's HIP alias. On the persistent route (T <= 48) the Op publishes
    // the response sequence as its completion signal; a wider call takes no signal, so a
    // one-thread publish kernel follows it in stream order. Staging, count, publication and
    // workspace are reused by the next program in stream order.
    void enqueue_layer(const ExpertMailboxView& ring, std::uint32_t layer, std::uint32_t tokens) {
        const bool signalled =
            tokens <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens);
        const auto* staged   = static_cast<const std::uint64_t*>(publication.data());
        auto* const sequence = &ring.slots[layer].response->sequence;
        const ops::MoeHelperCompletionSignal signal =
            signalled ? ops::MoeHelperCompletionSignal{.flag = sequence, .value = staged}
                      : ops::MoeHelperCompletionSignal{};
        expert_mailbox_hip_import(ring, layer, x.data(), ids.data(), weights.data(),
                                  static_cast<std::uint32_t*>(count.data()),
                                  static_cast<std::uint64_t*>(publication.data()), tokens, stream);
        static_assert(sizeof(ExpertDecodeResult) == 2);
        const auto& bank = banks[layer];
        ops::moe_helper_experts(
            ops::MoeHelperExpertsArgs{
                .tokens       = static_cast<const std::int32_t*>(count.data()),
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
        if (!signalled) { expert_mailbox_hip_publish(ring, layer, staged, tokens, stream); }
    }

    Impl(ExpertMailboxView mailbox, std::optional<ExpertMailboxView> split,
         ExpertPrefillView prefill_view, const std::array<ExpertHelperBank, 48>& bank_table,
         std::int32_t lanes, std::int32_t round_width, HelperPipeline pipeline,
         const HipStream& queue, const HipStream& response_queue)
        : stream(queue), response_stream(response_queue), capacity(mailbox.capacity),
          x(capacity * kExpertActivationBytes), ids(static_cast<std::size_t>(capacity) * 40),
          weights(static_cast<std::size_t>(capacity) * 40), count(sizeof(std::int32_t)),
          publication(sizeof(std::uint64_t)), workspace(static_cast<std::int32_t>(capacity)),
          prefill(prefill_view), banks(bank_table), prefill_capacity(prefill_view.capacity),
          prefill_x(std::size_t{prefill_capacity} * kExpertActivationBytes),
          prefill_scales(std::size_t{prefill_capacity} * kExpertPrefillScaleBytes),
          prefill_ids(std::size_t{prefill_capacity} * kExpertPrefillPlaneBytes),
          prefill_weights(std::size_t{prefill_capacity} * kExpertPrefillPlaneBytes),
          prefill_y(kExpertPrefillRing * std::size_t{prefill_capacity} * kExpertPrefillResultBytes),
          prefill_counts(kExpertPrefillRing * sizeof(std::uint32_t)),
          prefill_workspace(static_cast<std::int32_t>(prefill_capacity)) {
        try {
            for (auto* p : {&x, &ids, &weights, &count, &publication, &prefill_x, &prefill_scales,
                            &prefill_ids, &prefill_weights, &prefill_y}) {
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
                                     slot * std::size_t{prefill_capacity} * kExpertPrefillResultBytes;
                expert_mailbox_hip_prefill_export(
                    prefill, ExpertPrefillShape{.request = slot, .layer = 0, .tokens = 1,
                                               .activation_row_bytes = kExpertActivationBytes,
                                               .row_scales = false},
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
        for (const auto& [t, first] : shapes) {
            auto graph = std::make_unique<HipGraph>(stream);
            for (std::uint32_t layer = 0; layer < 48; ++layer) {
                if (first == 0) {
                    enqueue_layer(mailbox, layer, t);
                } else {
                    enqueue_layer(mailbox, layer, first);
                    enqueue_layer(*split, layer, t - first);
                }
            }
            graph->instantiate();
            graphs.emplace(std::pair{t, first}, std::move(graph));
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
    if (prefill.capacity <= static_cast<std::uint32_t>(ops::kMoeHelperPersistentMaxTokens) ||
        prefill.capacity > static_cast<std::uint32_t>(ops::kMoeHelperExpertsMaxTokens)) {
        throw std::invalid_argument("expert helper prefill capacity must exceed 48");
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
    const auto slot = shape.request % kExpertPrefillRing;
    auto* const count = static_cast<std::uint32_t*>(impl_->prefill_counts.data()) + slot;
    auto* const result = static_cast<std::byte*>(impl_->prefill_y.data()) +
                         slot * std::size_t{impl_->prefill_capacity} * kExpertPrefillResultBytes;
    // Reuse only after the previous export finished reading this slot, including on cancel.
    // The first lap needs no wait: the preceding round already drained both streams.
    if (shape.request >= kExpertPrefillRing) { impl_->exported[slot].wait(impl_->stream); }
    expert_mailbox_hip_prefill_import(impl_->prefill, shape, impl_->prefill_x.data(),
                                      impl_->prefill_scales.data(), impl_->prefill_ids.data(),
                                      impl_->prefill_weights.data(), count, impl_->stream);
    const auto& bank = impl_->banks[shape.layer];
    const bool a8    = shape.row_scales;
    ops::moe_helper_experts(
        ops::MoeHelperExpertsArgs{
            .tokens     = reinterpret_cast<const std::int32_t*>(count),
            // The grouped route serves max_tokens above 48; a shorter request still fits it.
            .max_tokens = static_cast<std::int32_t>(
                std::max<std::uint32_t>(shape.tokens, ops::kMoeHelperPersistentMaxTokens + 1)),
            .activation = a8 ? ops::MoeHelperActivationProfile::A8
                             : ops::MoeHelperActivationProfile::A16,
            .x          = a8 ? nullptr : static_cast<const std::uint16_t*>(impl_->prefill_x.data()),
            .x_e4m3     = a8 ? ops::MoeHelperE4m3Rows{
                                   .codes  = static_cast<const std::uint8_t*>(impl_->prefill_x.data()),
                                   .scales = static_cast<const float*>(impl_->prefill_scales.data())}
                             : ops::MoeHelperE4m3Rows{},
            .routes     = {.experts = static_cast<const std::int32_t*>(impl_->prefill_ids.data()),
                           .weights = static_cast<const float*>(impl_->prefill_weights.data())},
            .bank       = {.expert_table  = bank.records,
                           .matrix_scales = bank.matrix_scales,
                           .f3_books      = bank.f3_books},
            .y          = result,
            .output_dtype = ops::MoeHelperOutputDtype::Bf16},
        impl_->prefill_workspace, static_cast<hipStream_t>(impl_->stream.get()));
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

std::size_t ExpertHelperExecution::prefill_device_bytes() const noexcept {
    return impl_->prefill_x.size() + impl_->prefill_scales.size() + impl_->prefill_ids.size() +
           impl_->prefill_weights.size() + impl_->prefill_y.size() + impl_->prefill_counts.size() +
           ops::MoeHelperExpertsWorkspace::device_bytes(
               static_cast<std::int32_t>(impl_->prefill_capacity));
}

void ExpertHelperExecution::retire_joined_round() noexcept { impl_->pending = false; }

void ExpertHelperExecution::join() {
    if (impl_->pending) {
        impl_->completion.synchronize();
        impl_->pending = false;
    }
}
} // namespace ninfer::targets::qwen3_8_flash_next
