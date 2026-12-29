#include "targets/mistral5/impl/runtime/expert_helper_device.h"

#include "ninfer/ops/moe_helper_experts.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <exception>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::size_t kActivationBytes = kHelperGeometry.activation_bytes;
constexpr std::size_t kRouteBytes      = expert_route_plane_bytes(kHelperGeometry);
constexpr std::size_t kResultBytes     = kHelperGeometry.result_bytes;

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("expert helper: ") + what); }
}

// The imported planes of one request in device memory, for `tokens` columns.
struct Request {
    explicit Request(std::uint32_t tokens)
        : x(tokens * kActivationBytes), ids(tokens * kRouteBytes), weights(tokens * kRouteBytes) {}

    [[nodiscard]] std::size_t bytes() const noexcept {
        return x.size() + ids.size() + weights.size();
    }

    HipBuffer x, ids, weights;
};

// The helper Op over a request of up to max_tokens columns, the count read on the device.
void enqueue_experts(const Request& request, const ExpertHelperBank& bank, std::uint32_t max_tokens,
                     const std::uint32_t* tokens, void* y,
                     const ops::MoeHelperCompletionSignal& signal,
                     const std::uint32_t* yield_while, ops::MoeHelperExpertsWorkspace& workspace,
                     const HipStream& stream) {
    ops::moe_helper_experts(
        ops::MoeHelperExpertsArgs{
            .tokens       = reinterpret_cast<const std::int32_t*>(tokens),
            .max_tokens   = static_cast<std::int32_t>(max_tokens),
            .x            = static_cast<const std::uint16_t*>(request.x.data()),
            .routes       = {.experts = static_cast<const std::int32_t*>(request.ids.data()),
                             .weights = static_cast<const float*>(request.weights.data())},
            .bank         = {.expert_table = bank.records, .matrix_scales = bank.matrix_scales},
            .y            = y,
            .output_dtype = ops::MoeHelperOutputDtype::Fp32,
            .completion   = signal,
            .yield_while  = yield_while},
        workspace, static_cast<hipStream_t>(stream.get()));
}

void synchronize_or_terminate(std::initializer_list<const HipStream*> streams) noexcept {
    try {
        for (const HipStream* stream : streams) { stream->synchronize(); }
    } catch (...) { std::terminate(); }
}

} // namespace

// --- Rounds -------------------------------------------------------------------------------------

struct ExpertRoundExecution::Impl {
    const HipStream& stream;
    ExpertHelperBanks banks;
    // The import stages the planes, the compact count and the response's publication word, which
    // every layer of a round reuses in stream order.
    Request request;
    HipBuffer count, publication;
    ops::MoeHelperExpertsWorkspace workspace;
    std::map<std::uint32_t, std::unique_ptr<HipGraph>> graphs; // by the round's columns

    Impl(const ExpertMailboxView& view, const ExpertHelperBanks& bank_tables,
         const HipStream& queue)
        : stream(queue), banks(bank_tables), request(view.capacity), count(sizeof(std::uint32_t)),
          publication(sizeof(std::uint64_t)),
          workspace(kHelperMoe, static_cast<std::int32_t>(view.capacity)) {}

    // One graph: every layer's import and expert Op, then the round's end stamp. The Op writes the
    // answer in place through the mailbox's HIP alias and publishes it as its completion signal.
    [[nodiscard]] std::unique_ptr<HipGraph> capture(const ExpertMailboxView& view,
                                                    std::uint32_t tokens) {
        auto graph          = std::make_unique<HipGraph>(stream);
        auto* const compact = static_cast<std::uint32_t*>(count.data());
        auto* const staged  = static_cast<std::uint64_t*>(publication.data());
        for (std::uint32_t layer = 0; layer < kHelperLayers; ++layer) {
            const ExpertMailboxSlot& slot = view.slots[layer];
            expert_mailbox_hip_import(view, layer, request.x.data(), nullptr, request.ids.data(),
                                      request.weights.data(), compact, staged, tokens, stream);
            enqueue_experts(request, banks.at(layer), tokens, compact, slot.partial,
                            {.flag = &slot.response->word, .value = staged}, nullptr, workspace,
                            stream);
        }
        expert_mailbox_hip_round_end(view, stream);
        graph->instantiate();
        return graph;
    }

    // Captures the graphs and runs every kernel they can dispatch once with a count of zero: the
    // Op's kernels and grids depend only on max_tokens, and N = 0 reads no route, record or
    // activation and writes no output.
    void prepare(const ExpertMailboxView& view, std::span<const std::uint32_t> round_tokens) {
        const HipBuffer output(std::size_t{view.capacity} * kResultBytes);
        try {
            for (const HipBuffer* buffer :
                 {&request.x, &request.ids, &request.weights, &count, &publication}) {
                hip_zero(buffer->data(), buffer->size(), stream);
            }
            for (const std::uint32_t tokens : round_tokens) {
                if (!graphs.contains(tokens)) { graphs.emplace(tokens, capture(view, tokens)); }
            }
            for (const std::uint32_t tokens : round_tokens) {
                enqueue_experts(request, banks.front(), tokens,
                                static_cast<const std::uint32_t*>(count.data()), output.data(), {},
                                nullptr, workspace, stream);
            }
            stream.synchronize();
        } catch (...) {
            // Queued kernels use `output` and the storage that the owner's unwinding destroys.
            synchronize_or_terminate({&stream});
            throw;
        }
    }
};

ExpertRoundExecution::ExpertRoundExecution(const ExpertMailboxView& view,
                                           const ExpertHelperBanks& banks,
                                           std::span<const std::uint32_t> round_tokens,
                                           const HipStream& stream) {
    require(view.capacity >= 1 && view.capacity <= kHelperRoundTokens,
            "a round has 1 to 48 columns");
    require(!round_tokens.empty() && std::ranges::all_of(round_tokens,
                                                         [&](std::uint32_t tokens) {
                                                             return tokens >= 1 &&
                                                                    tokens <= view.capacity;
                                                         }),
            "every round must fit the mailbox");
    impl_ = std::make_unique<Impl>(view, banks, stream);
    impl_->prepare(view, round_tokens);
}

ExpertRoundExecution::~ExpertRoundExecution() { synchronize_or_terminate({&impl_->stream}); }

void ExpertRoundExecution::launch(std::uint32_t tokens) {
    const auto found = impl_->graphs.find(tokens);
    require(found != impl_->graphs.end(), "no graph was instantiated for the round's columns");
    found->second->launch(impl_->stream);
}

const std::uint32_t* ExpertRoundExecution::busy() const noexcept {
    return impl_->workspace.busy();
}

std::size_t ExpertRoundExecution::device_bytes() const noexcept {
    return impl_->request.bytes() + impl_->count.size() + impl_->publication.size() +
           ops::MoeHelperExpertsWorkspace::device_bytes(kHelperMoe,
                                                        impl_->workspace.max_tokens());
}

// --- Prefill ------------------------------------------------------------------------------------

struct ExpertPrefillExecution::Impl {
    const HipStream& stream;
    const HipStream& response_stream;
    ExpertHelperBanks banks;
    ExpertPrefillView view;
    const std::uint32_t* yield_while; // of the expert Op; null without yielding
    // Requests share one set of planes and the workspace on the stream; the response stream copies
    // result r % kHelperPrefillResults out while the next request computes.
    Request request;
    HipBuffer results, counts;
    ops::MoeHelperExpertsWorkspace workspace;
    std::array<HipEvent, kHelperPrefillResults> computed, exported;

    Impl(const ExpertPrefillView& ring, const ExpertHelperBanks& bank_tables,
         const std::uint32_t* rounds_busy, const HipStream& queue, const HipStream& response_queue)
        : stream(queue), response_stream(response_queue), banks(bank_tables), view(ring),
          yield_while(rounds_busy), request(ring.ring.tokens),
          results(kHelperPrefillResults * std::size_t{ring.ring.tokens} * kResultBytes),
          counts(kHelperPrefillResults * sizeof(std::uint32_t)),
          workspace(kHelperMoe, static_cast<std::int32_t>(ring.ring.tokens)) {}

    [[nodiscard]] void* result(std::uint32_t slot) const {
        return static_cast<std::byte*>(results.data()) +
               slot * std::size_t{view.ring.tokens} * kResultBytes;
    }

    [[nodiscard]] std::uint32_t* result_count(std::uint32_t slot) const {
        return static_cast<std::uint32_t*>(counts.data()) + slot;
    }

    void compute(std::uint32_t layer, std::uint32_t tokens, std::uint32_t slot) {
        // A sub-chunk of 48 or fewer columns still takes the grouped route, whose workspace and
        // warm-up this ring has.
        enqueue_experts(request, banks.at(layer), std::max(tokens, kHelperPrefillMinTokens),
                        result_count(slot), result(slot), {}, yield_while, workspace, stream);
    }

    void enqueue_export(const ExpertPrefillShape& shape, std::uint32_t slot) {
        computed.at(slot).record(stream);
        computed.at(slot).wait(response_stream);
        expert_mailbox_hip_prefill_export(view, shape, result(slot), result_count(slot),
                                          response_stream);
        exported.at(slot).record(response_stream);
    }

    // Runs every kernel a request can dispatch once with a count of zero, as the rounds do. No
    // round is active, so the exports' tickets carry the idle control sequence, which is older
    // than that of every later round.
    void prepare() {
        try {
            for (const HipBuffer* buffer :
                 {&request.x, &request.ids, &request.weights, &results, &counts}) {
                hip_zero(buffer->data(), buffer->size(), stream);
            }
            for (std::uint32_t slot = 0; slot < kHelperPrefillResults; ++slot) {
                compute(0, view.ring.tokens, slot);
                enqueue_export({.request = slot,
                                .layer   = 0,
                                .tokens  = 1,
                                .form    = expert_prefill_a16(kHelperGeometry)},
                               slot);
                exported.at(slot).wait(stream);
            }
            stream.synchronize();
            response_stream.synchronize();
        } catch (...) {
            // Queued kernels use the storage that the owner's unwinding destroys.
            synchronize_or_terminate({&stream, &response_stream});
            throw;
        }
    }
};

ExpertPrefillExecution::ExpertPrefillExecution(const ExpertPrefillView& view,
                                               const ExpertHelperBanks& banks,
                                               const std::uint32_t* yield_while,
                                               const HipStream& stream,
                                               const HipStream& response_stream) {
    require(view.ring.entries == kHelperPrefillEntries &&
                view.ring.tokens >= kHelperPrefillMinTokens &&
                view.ring.tokens <= kHelperPrefillMaxTokens,
            "the prefill ring needs four entries of 49 to 4096 tokens");
    impl_ = std::make_unique<Impl>(view, banks, yield_while, stream, response_stream);
    impl_->prepare();
}

ExpertPrefillExecution::~ExpertPrefillExecution() {
    synchronize_or_terminate({&impl_->stream, &impl_->response_stream});
}

void ExpertPrefillExecution::launch(const ExpertPrefillShape& shape) {
    require(expert_prefill_shape_valid(shape, kHelperGeometry, impl_->view.ring.tokens),
            "invalid prefill request");
    const std::uint32_t slot = shape.request % kHelperPrefillResults;
    // The slot is free once its previous answer was copied out. A round's first requests need no
    // wait: the round before was joined on both streams.
    if (shape.request >= kHelperPrefillResults) { impl_->exported.at(slot).wait(impl_->stream); }
    expert_mailbox_hip_prefill_import(impl_->view, shape, impl_->request.x.data(), nullptr,
                                      impl_->request.ids.data(), impl_->request.weights.data(),
                                      impl_->result_count(slot), impl_->stream);
    impl_->compute(shape.layer, shape.tokens, slot);
    impl_->enqueue_export(shape, slot);
}

std::size_t ExpertPrefillExecution::device_bytes() const noexcept {
    return impl_->request.bytes() + impl_->results.size() + impl_->counts.size() +
           ops::MoeHelperExpertsWorkspace::device_bytes(kHelperMoe,
                                                        impl_->workspace.max_tokens());
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
