#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts.h"

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
#    include "runtime/expert_offload/expert_helper_set.h"
#    include "runtime/expert_offload/expert_model.h"
#    include "runtime/expert_offload/expert_side_table.h"
#    include "runtime/expert_offload/round_geometry.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
// Helper VRAM the bank leaves free of the helper's bank budget (Program constructor).
constexpr std::uint64_t kHelperBankMarginBytes = std::uint64_t{512} << 20;
#endif

// Input words per column: token id, position, lane.
constexpr std::int32_t kInputRows = 3;

ProgramOptions validated(const ProgramOptions& options) {
    if (options.lanes < 1 || options.lanes > kMaxLanes || options.prefill_chunk < 1 ||
        options.prefill_chunk > kMaxForwardTokens || options.head_columns < 1 ||
        options.head_columns > options.prefill_chunk || options.max_context < 1 ||
        options.max_context > kMaxContext || options.kv_capacity_tokens < options.max_context ||
        options.max_verify_width < 1 || options.max_verify_width > ops::kSparseMqaWindow ||
        std::int64_t{options.lanes} * options.max_verify_width > options.prefill_chunk) {
        throw std::invalid_argument(
            "DeepSeek program: lanes (1..12), prefill chunk (1..4096, at least lanes x verify "
            "width), head columns (1..prefill chunk), verify width (1..128), max context "
            "(1..1048576) and a KV capacity of at least one max context are required");
    }
    if (!options.expert_helper_pci.empty()) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        if (options.max_verify_width > runtime::expert_offload::kExpertRoundMaxWidth) {
            throw std::invalid_argument(
                "DeepSeek program: with an expert helper the verify width is at most 8");
        }
#else
        throw std::invalid_argument(
            "DeepSeek program: an expert helper requires NINFER_ENABLE_HIP_EXPERT_HELPER=ON");
#endif
    }
    return options;
}

std::int32_t pages_for(std::int64_t positions) {
    const std::int64_t pages =
        (positions + ops::kCompressedPageTokens - 1) / ops::kCompressedPageTokens;
    if (pages > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("DeepSeek program: KV capacity exceeds the page index range");
    }
    return static_cast<std::int32_t>(pages);
}

} // namespace

void Program::validate_sampling(const LaneSampling& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty) ||
        sampling.suppressed_tokens.size() >
            static_cast<std::size_t>(ops::SamplingConfig::kMaximumSuppressedTokens)) {
        throw std::invalid_argument("DeepSeek program: invalid lane sampling");
    }
    for (const std::int32_t token : sampling.suppressed_tokens) {
        if (token < 0 || token >= kVocab) {
            throw std::invalid_argument(
                "DeepSeek program: suppressed token outside the vocabulary");
        }
    }
    if (sampling.typical_exclude < -1 || sampling.typical_exclude >= kVocab) {
        throw std::invalid_argument("DeepSeek program: typical exclusion outside the vocabulary");
    }
}

namespace {

void validate_tokens(std::span<const std::int32_t> tokens) {
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= kVocab) {
            throw std::invalid_argument("DeepSeek program: token id outside the vocabulary");
        }
    }
}

// BF16 bits to FP32 (exact).
float widen(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float value              = 0.0F;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

} // namespace

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : model_(model), options_(validated(options)), device_(device),
      token_counts_(static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(options_.lanes) *
                    sizeof(std::int32_t)),
      inputs_(
          (static_cast<std::size_t>(kInputRows) * static_cast<std::size_t>(options_.prefill_chunk) +
           kMaxLanes) *
          sizeof(std::int32_t)),
      configs_(static_cast<std::size_t>(options_.prefill_chunk) *
               (sizeof(ops::SamplingConfig) + sizeof(std::int32_t))),
      sampled_(1), logits_(1),
      routes_(static_cast<std::size_t>(kLayers) * kRoutes *
              static_cast<std::size_t>(options_.prefill_chunk) * sizeof(std::int32_t)),
      lanes_(static_cast<std::size_t>(options_.lanes)) {
    device_.bind_to_current_thread();
    feeder_ = std::make_unique<EngramFeeder>(options_.engram_tier, model.engram_binding(),
                                             model.engram_hash(), options_.engram_ram_bytes,
                                             options_.prefill_chunk);
    state_  = std::make_unique<State>(options_.lanes, pages_for(options_.kv_capacity_tokens),
                                      pages_for(options_.max_context));
    // The head and sampler cover the widest of a prefill head call and a verify of every lane.
    const std::int32_t head_columns =
        std::max(options_.head_columns, options_.lanes * options_.max_verify_width);

    runtime::expert_offload::ExpertHelper* helper = nullptr;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (!options_.expert_helper_pci.empty()) {
        namespace eo          = runtime::expert_offload;
        const auto model_view = expert_offload_model(kExpertRouteCounts);
        const std::array<std::string, 1> pcis{options_.expert_helper_pci};
        const std::optional<targets::ExpertHelperRoleAssignment> roles;
        const eo::ExpertSideTable sides;
        helpers_ = std::make_unique<eo::ExpertHelperSet>(
            model_view,
            eo::ExpertHelperSetOptions{.pcis        = pcis,
                                       .roles       = roles,
                                       .lanes       = options_.lanes,
                                       .round_width = options_.max_verify_width,
                                       .prefill_tokens =
                                           static_cast<std::uint32_t>(options_.prefill_chunk),
                                       .pipeline  = eo::HelperPipeline::Disabled,
                                       .sides     = sides,
                                       .residency = eo::ExpertResidencyMode::Static},
            device_.stream);
        helper = &helpers_->hot();
    }
#endif

    // Measured after the helper's construction, which allocates its 5090 panels.
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::uint64_t other =
        Forward::workspace_bytes(*state_, options_.prefill_chunk, head_columns) +
        options_.device_reserve_bytes;
    const std::uint64_t budget = free_bytes > other ? free_bytes - other : 0;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        const std::optional<runtime::expert_offload::ExpertBankBudget> bank =
            helper->bank_budget(0);
        if (!bank) {
            throw std::runtime_error(
                "DeepSeek program: the expert helper's free VRAM does not cover its reserve");
        }
        // The bank is one allocation beside the helper's reserve. On the R9700 a bank of the
        // whole budget can fail although the budget is free (33.24 GB beside a 4,096-token prefill
        // reserve failed, 33.03 GB succeeded), so the bank leaves kHelperBankMarginBytes unused.
        const std::uint64_t free_bank     = bank->free_bytes - bank->reserve_bytes;
        const std::uint64_t helper_budget = free_bank > kHelperBankMarginBytes
                                                ? (free_bank - kHelperBankMarginBytes) / 256 * 256
                                                : 0;
        const ExpertPlacementPlan plan =
            plan_helper_expert_placement(kExpertRouteCounts, budget, helper_budget);
        // A helper without records would fail every round; the option asks for a split.
        if (plan.helper_bytes == 0) {
            throw std::runtime_error("DeepSeek program: the expert placement gives the helper no "
                                     "records");
        }
        experts_ = std::make_unique<ExpertPlacement>(model.expert_records(), plan, device,
                                                     helpers_.get(), kExpertRouteCounts);
    }
#endif
    if (!experts_) {
        experts_ = std::make_unique<ExpertPlacement>(
            model.expert_records(), plan_expert_placement(kExpertRouteCounts, budget), device);
    }
    forward_ = std::make_unique<Forward>(model.view(), *experts_, *state_, options_.prefill_chunk,
                                         head_columns, helper);
    sampled_ = PinnedHostBuffer(forward_->sampled_layout().bytes);
    logits_  = PinnedHostBuffer(static_cast<std::size_t>(kVocab) *
                                static_cast<std::size_t>(head_columns) * sizeof(std::uint16_t));

    mask_exchange_ = std::make_unique<MaskExchange>(static_cast<std::size_t>(options_.lanes),
                                                    static_cast<std::size_t>(kAllowedTokenWords),
                                                    device_.host_stream);
    decode_graphs_.resize(static_cast<std::size_t>(options_.lanes));
    grammar_graphs_.resize(static_cast<std::size_t>(options_.lanes));
    if (options_.execution == DecodeExecution::Graph) {
        // Capture reads no input contents: every shape is fixed by the batch, so lane 0 at
        // position 0 stands in for the batch's inputs, and the commit and sampling read only
        // their device lists and configurations.
        for (std::int32_t b = 1; b <= options_.lanes; ++b) {
            Graph& graph = decode_graphs_[static_cast<std::size_t>(b - 1)];
            graph.definition.capture(device_.stream, [this, b] {
                forward_->layers(b, 0, 0, WindowWrite::Append, device_.stream);
                forward_->commit(b, forward_->buffers().iota_columns, b, device_.stream);
                forward_->head(0, b, device_.stream);
                forward_->sample(0, b, ops::kSamplePurposeDecode, device_.stream);
            });
            graph.executable.instantiate(graph.definition);
            graph.executable.upload(device_.stream);
            // The grammar graph forks the mask exchange; capture needs only its fixed addresses.
            Graph& grammar = grammar_graphs_[static_cast<std::size_t>(b - 1)];
            grammar.definition.capture(device_.stream,
                                       [this, b] { enqueue_grammar_decode(b, device_.stream); });
            grammar.executable.instantiate(grammar.definition);
            grammar.executable.upload(device_.stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    }
}

std::int64_t Program::kv_capacity_tokens() const noexcept {
    return std::int64_t{options_.kv_capacity_tokens};
}

std::int64_t Program::kv_free_tokens() const noexcept {
    return std::int64_t{state_->free_pages()} * ops::kCompressedPageTokens;
}

bool Program::can_admit(std::int64_t reserve_tokens) const noexcept {
    if (reserve_tokens < 1 || reserve_tokens > options_.max_context) { return false; }
    const bool lane_free =
        std::any_of(lanes_.begin(), lanes_.end(), [](const LaneControl& l) { return !l.open; });
    // reserve_tokens <= max_context, so the page count fits the pool's page index range.
    const std::int64_t pages =
        (reserve_tokens + ops::kCompressedPageTokens - 1) / ops::kCompressedPageTokens;
    return lane_free && pages <= state_->free_pages();
}

std::optional<Lane> Program::open_lane(std::int64_t reserve_tokens, const LaneSampling& sampling) {
    validate_sampling(sampling);
    if (!can_admit(reserve_tokens)) { return std::nullopt; }
    const auto it =
        std::find_if(lanes_.begin(), lanes_.end(), [](const LaneControl& l) { return !l.open; });
    const auto lane = static_cast<Lane>(it - lanes_.begin());
    if (!state_->reserve(lane, reserve_tokens, device_.stream)) { return std::nullopt; }
    CUDA_CHECK(cudaMemsetAsync(
        static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::ptrdiff_t>(lane) * kVocab, 0,
        static_cast<std::size_t>(kVocab) * sizeof(std::int32_t), device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    *it = LaneControl{.open     = true,
                      .position = 0,
                      .reserved = reserve_tokens,
                      .sampling = sampling,
                      .history  = {}};
    return lane;
}

void Program::close_lane(Lane lane) {
    require_no_pending_verify();
    static_cast<void>(open_control(lane));
    state_->release(lane, device_.stream);
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    lanes_[static_cast<std::size_t>(lane)] = LaneControl{};
}

void Program::set_sampling(Lane lane, const LaneSampling& sampling) {
    validate_sampling(sampling);
    open_control(lane).sampling = sampling;
}

std::int64_t Program::position(Lane lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).position;
}

std::int64_t Program::reserved(Lane lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).reserved;
}

void Program::require_no_pending_verify() const {
    if (verify_width_ != 0) {
        throw std::logic_error("DeepSeek program: a verify awaits commit_verify()");
    }
}

Program::LaneControl& Program::open_control(Lane lane) {
    if (lane < 0 || lane >= options_.lanes || !lanes_[static_cast<std::size_t>(lane)].open) {
        throw std::invalid_argument("DeepSeek program: the lane is not open");
    }
    return lanes_[static_cast<std::size_t>(lane)];
}

ops::SamplingConfig Program::sampling_config(Lane lane) const {
    const LaneSampling& s = lanes_[static_cast<std::size_t>(lane)].sampling;
    ops::SamplingConfig config{};
    config.temperature       = s.temperature;
    config.top_k             = s.top_k;
    config.top_p             = s.top_p;
    config.min_p             = s.min_p;
    config.presence_penalty  = s.presence_penalty;
    config.frequency_penalty = s.frequency_penalty;
    config.p_less            = s.p_less ? 1 : 0;
    config.seed              = s.seed;
    config.token_counts =
        static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::ptrdiff_t>(lane) * kVocab;
    config.suppressed_token_count = static_cast<std::int32_t>(s.suppressed_tokens.size());
    for (std::size_t i = 0; i < s.suppressed_tokens.size(); ++i) {
        config.suppressed_tokens[i] = s.suppressed_tokens[i];
    }
    config.typical_exclude = s.typical_exclude;
    return config;
}

void Program::upload_columns(std::span<const EngramFeeder::Segment> segments, std::int32_t t) {
    cudaStream_t s    = device_.stream;
    ForwardBuffers& b = forward_->buffers();
    // The previous forward has completed, so neither staging is still being read.
    feeder_->gather(segments);
    const auto max_tokens  = static_cast<std::size_t>(forward_->max_tokens());
    const auto column_size = static_cast<std::size_t>(t) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpy2DAsync(b.inputs.data, max_tokens * sizeof(std::int32_t), inputs_.data(),
                                 column_size, column_size, kInputRows, cudaMemcpyHostToDevice, s));
    // The staging holds the rows of both Engram layers, layer-major.
    const std::span<const std::uint8_t> rows = feeder_->staging();
    const std::size_t layer_bytes            = static_cast<std::size_t>(t) * kEngramColumnBytes;
    CUDA_CHECK(cudaMemcpy2DAsync(b.engram_block.data, max_tokens * kEngramColumnBytes, rows.data(),
                                 layer_bytes, layer_bytes, kEngramLayerIds.size(),
                                 cudaMemcpyHostToDevice, s));
}

bool Program::upload_sampling(std::span<const Lane> rows, std::span<const std::uint8_t> masked) {
    ForwardBuffers& b = forward_->buffers();
    auto* configs     = static_cast<ops::SamplingConfig*>(configs_.data());
    auto* enabled     = reinterpret_cast<std::int32_t*>(configs + rows.size());
    bool any          = false;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        configs[i] = sampling_config(rows[i]);
        if (!masked.empty() && masked[i] != 0) {
            configs[i].allowed_token_words = mask_exchange_->device_row(i);
        }
        const bool report = lanes_[static_cast<std::size_t>(rows[i])].sampling.top_logprobs;
        enabled[i]        = report ? 1 : 0;
        any               = any || report;
    }
    CUDA_CHECK(cudaMemcpyAsync(b.sampling_configs.data, configs,
                               rows.size() * sizeof(ops::SamplingConfig), cudaMemcpyHostToDevice,
                               device_.stream));
    if (any) {
        CUDA_CHECK(cudaMemcpyAsync(b.logprob_rows.data, enabled, rows.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device_.stream));
    }
    return any;
}

void Program::read_sampled(std::span<const Lane> rows, bool logprobs, std::span<SampledToken> out) {
    const auto count             = static_cast<std::int32_t>(rows.size());
    const ForwardBuffers& b      = forward_->buffers();
    const SampledLayout& layout  = forward_->sampled_layout();
    const std::size_t copy_bytes = logprobs ? layout.bytes : count * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(sampled_.data(), b.sampled.data, copy_bytes, cudaMemcpyDeviceToHost,
                               device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    const auto* base   = static_cast<const std::byte*>(sampled_.data());
    const auto* tokens = reinterpret_cast<const std::int32_t*>(base);
    const auto* lp     = reinterpret_cast<const float*>(base + layout.logprob);
    const auto* ids    = reinterpret_cast<const std::int32_t*>(base + layout.top_ids);
    const auto* top    = reinterpret_cast<const float*>(base + layout.top_logprobs);
    for (std::int32_t j = 0; j < count; ++j) {
        SampledToken& token = out[static_cast<std::size_t>(j)];
        token               = SampledToken{};
        token.token         = tokens[j];
        if (logprobs) {
            token.logprob = lp[j];
            for (std::int32_t k = 0; k < kTopLogprobs; ++k) {
                const auto at = static_cast<std::size_t>(j) * kTopLogprobs + k;
                token.top_ids.at(static_cast<std::size_t>(k))      = ids[at];
                token.top_logprobs.at(static_cast<std::size_t>(k)) = top[at];
            }
        }
    }
}

void Program::prepare(Graph& graph, const std::function<void()>& enqueue) {
    if (options_.execution == DecodeExecution::Eager || graph.executable.ready()) { return; }
    graph.definition.capture(device_.stream, enqueue);
    graph.executable.instantiate(graph.definition);
    graph.executable.upload(device_.stream);
}

bool Program::bind_masks(const RoundMasks* masks, std::size_t rows) {
    if (masks == nullptr) { return false; }
    if (masks->masked.size() != rows) {
        throw std::invalid_argument("DeepSeek program: one mask flag per sampled row");
    }
    if (std::none_of(masks->masked.begin(), masks->masked.end(),
                     [](std::uint8_t flag) { return flag != 0; })) {
        return false;
    }
    mask_exchange_->bind(masks->masked, masks->fill);
    return true;
}

namespace {

// Drains the mask exchange when a sampling call unwinds after forking it, so no host node runs
// against a fill whose referents the caller releases.
class MaskDrain {
public:
    MaskDrain(MaskExchange& exchange, cudaStream_t compute, bool armed) noexcept
        : exchange_(exchange), compute_(compute), armed_(armed),
          exceptions_(std::uncaught_exceptions()) {}

    MaskDrain(const MaskDrain&)            = delete;
    MaskDrain& operator=(const MaskDrain&) = delete;

    ~MaskDrain() {
        if (armed_ && std::uncaught_exceptions() > exceptions_) { exchange_.drain(compute_); }
    }

private:
    MaskExchange& exchange_;
    cudaStream_t compute_;
    bool armed_;
    int exceptions_;
};

} // namespace

void Program::run(Graph& graph, const std::function<void()>& enqueue) {
    if (options_.execution == DecodeExecution::Eager) {
        enqueue();
        return;
    }
    prepare(graph, enqueue);
    graph.executable.launch(device_.stream);
}

void Program::advance(LaneControl& control, std::span<const std::int32_t> tokens) {
    control.position += static_cast<std::int64_t>(tokens.size());
    control.history.insert(control.history.end(), tokens.begin(), tokens.end());
    constexpr auto kHistory = static_cast<std::size_t>(kEngramMaxNgram - 1);
    if (control.history.size() > kHistory) {
        control.history.erase(control.history.begin(),
                              control.history.end() - static_cast<std::ptrdiff_t>(kHistory));
    }
}

void Program::emit_routes(std::int64_t first, std::int32_t t, const RouteSink& sink) {
    // Layer L's ids lie at element L * route_stride() of the route buffer.
    const std::size_t width = static_cast<std::size_t>(kRoutes) * t * sizeof(std::int32_t);
    CUDA_CHECK(
        cudaMemcpy2DAsync(routes_.data(), width, forward_->buffers().route_ids.data,
                          static_cast<std::size_t>(forward_->route_stride()) * sizeof(std::int32_t),
                          width, kLayers, cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    sink(first, t,
         {static_cast<const std::int32_t*>(routes_.data()),
          static_cast<std::size_t>(kLayers) * kRoutes * t});
}

void Program::emit_logits(std::int64_t first, std::int32_t count, const LogitsSink& sink) {
    CUDA_CHECK(cudaMemcpyAsync(logits_.data(), forward_->buffers().logits.data,
                               static_cast<std::size_t>(kVocab) * count * sizeof(std::uint16_t),
                               cudaMemcpyDeviceToHost, device_.stream));
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    const auto* bits = static_cast<const std::uint16_t*>(logits_.data());
    std::vector<float> row(static_cast<std::size_t>(kVocab));
    for (std::int32_t j = 0; j < count; ++j) {
        const std::uint16_t* column = bits + static_cast<std::size_t>(j) * kVocab;
        std::transform(column, column + kVocab, row.begin(), widen);
        sink(first + j, row);
    }
}

void Program::run_round(std::int32_t rows, std::int32_t width,
                        const std::function<void()>& forward) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        helpers_->check_failure();
        try {
            helpers_->begin_round(rows, width, runtime::expert_offload::HelperRoundSplit::Whole);
            forward();
            helpers_->finish_round();
        } catch (...) {
            helpers_->cancel_and_drain();
            throw;
        }
        return;
    }
#endif
    static_cast<void>(rows);
    static_cast<void>(width);
    forward();
}

void Program::run_prefill_round(const std::function<void()>& forward) {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        helpers_->check_failure();
        try {
            const std::array requests{static_cast<std::uint32_t>(kLayers)};
            helpers_->begin_prefill_round(requests);
            forward();
            helpers_->hot().seal_prefill_round();
            helpers_->finish_round();
        } catch (...) {
            helpers_->cancel_and_drain();
            throw;
        }
        return;
    }
#endif
    forward();
}

void Program::prefill_forward(Lane lane, std::span<const std::int32_t> tokens, const Append& append,
                              bool last_logits, SampledToken* sample, const RoundMasks* masks) {
    LaneControl& l        = lanes_[static_cast<std::size_t>(lane)];
    const auto t          = static_cast<std::int32_t>(tokens.size());
    cudaStream_t s        = device_.stream;
    const std::int64_t p0 = l.position;
    const auto start      = static_cast<std::int32_t>(p0);
    const bool masked     = sample != nullptr && bind_masks(masks, 1);

    auto* words = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < t; ++i) {
        words[i]                         = tokens[static_cast<std::size_t>(i)];
        words[t + i]                     = start + i;
        words[std::ptrdiff_t{2} * t + i] = lane;
    }
    const EngramFeeder::Segment segment{l.history, tokens};
    upload_columns(std::span(&segment, 1), t);
    // The commit column is the last one: the frontier the sub-chunk leaves.
    std::int32_t* commit = words + std::ptrdiff_t{kInputRows} * t;
    *commit              = t - 1;
    ForwardBuffers& b    = forward_->buffers();
    CUDA_CHECK(cudaMemcpyAsync(b.commit_columns.data, commit, sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));

    // The mask of the sampled token is built while the sub-chunk's forward runs; the helper's
    // round joins only the compute stream, so the host branch keeps running past it.
    const MaskDrain drain(*mask_exchange_, s, masked);
    cudaEvent_t masks_ready = masked ? mask_exchange_->enqueue(s, 1) : nullptr;
    run_prefill_round([&] {
        forward_->layers(t, lane, start, WindowWrite::Stage, s);
        forward_->commit(t, b.commit_columns, 1, s);
    });

    if (append.routes != nullptr) { emit_routes(p0, t, *append.routes); }
    if (append.logits != nullptr && (append.all_logits || last_logits)) {
        const std::int32_t first = append.all_logits ? 0 : t - 1;
        for (std::int32_t c = first; c < t; c += options_.head_columns) {
            const std::int32_t count = std::min(options_.head_columns, t - c);
            forward_->head(c, count, s);
            last_head_columns_ = count;
            emit_logits(p0 + c, count, *append.logits);
        }
    }
    if (sample != nullptr) {
        forward_->head(t - 1, 1, s);
        last_head_columns_              = 1;
        const Lane rows[]               = {lane};
        const std::uint8_t row_masked[] = {static_cast<std::uint8_t>(masked ? 1 : 0)};
        const bool report               = upload_sampling(rows, row_masked);
        if (masks_ready != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(s, masks_ready, 0)); }
        forward_->sample(t - 1, 1, ops::kSamplePurposePrefill, s);
        if (report) { forward_->logprobs(1, s); }
        read_sampled(rows, report, std::span(sample, 1));
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    advance(l, tokens);
}

PrefillStep Program::prefill_step(Lane lane, std::span<const std::int32_t> remaining,
                                  const RoundMasks* masks) {
    require_no_pending_verify();
    LaneControl& l = open_control(lane);
    if (remaining.empty()) {
        throw std::invalid_argument("DeepSeek program: prefill_step without prompt tokens");
    }
    const std::size_t n = std::min(remaining.size(), static_cast<std::size_t>(kSuperChunkTokens));
    if (static_cast<std::int64_t>(n) > l.reserved - l.position) {
        throw std::invalid_argument("DeepSeek program: the prompt exceeds the lane's reservation");
    }
    validate_tokens(remaining.first(n));
    PrefillStep step;
    step.consumed    = static_cast<std::int32_t>(n);
    step.complete    = n == remaining.size();
    const auto chunk = static_cast<std::size_t>(options_.prefill_chunk);
    for (std::size_t first = 0; first < n; first += chunk) {
        const std::size_t count = std::min(chunk, n - first);
        const bool last         = first + count == n;
        prefill_forward(lane, remaining.subspan(first, count), Append{}, false,
                        last && step.complete ? &step.next : nullptr, masks);
    }
    return step;
}

void Program::decode(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                     std::span<SampledToken> next, const RoundMasks* masks) {
    require_no_pending_verify();
    const auto b = static_cast<std::int32_t>(lanes.size());
    if (b < 1 || b > options_.lanes || tokens.size() != lanes.size() ||
        next.size() != lanes.size()) {
        throw std::invalid_argument(
            "DeepSeek program: decode of 1..lanes rows with one token each");
    }
    validate_tokens(tokens);
    std::array<EngramFeeder::Segment, kMaxLanes> segments{};
    auto* words = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < b; ++i) {
        const Lane lane = lanes[static_cast<std::size_t>(i)];
        LaneControl& l  = open_control(lane);
        if (l.position >= l.reserved || std::count(lanes.begin(), lanes.begin() + i, lane) != 0) {
            throw std::invalid_argument(
                "DeepSeek program: decode rows must be distinct lanes below their reservation");
        }
        words[i]                         = tokens[static_cast<std::size_t>(i)];
        words[b + i]                     = static_cast<std::int32_t>(l.position);
        words[std::ptrdiff_t{2} * b + i] = lane;
        segments.at(static_cast<std::size_t>(i)) =
            EngramFeeder::Segment{l.history, tokens.subspan(static_cast<std::size_t>(i), 1)};
    }
    upload_columns(std::span(segments.data(), static_cast<std::size_t>(b)), b);
    const bool masked = bind_masks(masks, lanes.size());
    const bool report =
        upload_sampling(lanes, masked ? masks->masked : std::span<const std::uint8_t>{});
    cudaStream_t s = device_.stream;
    const MaskDrain drain(*mask_exchange_, s, masked);
    // The grammar graph's mask exchange runs inside the helper's round: its sampling waits for
    // the masks, and finish_round waits for that sampling.
    run_round(b, 1, [&] {
        if (masked) {
            run(grammar_graphs_[static_cast<std::size_t>(b - 1)],
                [this, b, s] { enqueue_grammar_decode(b, s); });
            return;
        }
        run(decode_graphs_[static_cast<std::size_t>(b - 1)], [this, b, s] {
            forward_->layers(b, 0, 0, WindowWrite::Append, s);
            forward_->commit(b, forward_->buffers().iota_columns, b, s);
            forward_->head(0, b, s);
            forward_->sample(0, b, ops::kSamplePurposeDecode, s);
        });
    });
    last_head_columns_ = b;
    if (report) { forward_->logprobs(b, s); }
    read_sampled(lanes, report, next);
    for (std::int32_t i = 0; i < b; ++i) {
        advance(lanes_[static_cast<std::size_t>(lanes[static_cast<std::size_t>(i)])],
                tokens.subspan(static_cast<std::size_t>(i), 1));
    }
}

void Program::enqueue_grammar_decode(std::int32_t b, cudaStream_t s) {
    // The exchange forks at the start of the forward and joins only the sampling.
    cudaEvent_t ready = mask_exchange_->enqueue(s, static_cast<std::size_t>(b));
    forward_->layers(b, 0, 0, WindowWrite::Append, s);
    forward_->commit(b, forward_->buffers().iota_columns, b, s);
    forward_->head(0, b, s);
    CUDA_CHECK(cudaStreamWaitEvent(s, ready, 0));
    forward_->sample(0, b, ops::kSamplePurposeDecode, s);
}

void Program::verify(std::span<const Lane> lanes, std::span<const std::int32_t> tokens,
                     std::int32_t width) {
    require_no_pending_verify();
    const auto b = static_cast<std::int32_t>(lanes.size());
    if (b < 1 || b > options_.lanes || width < 1 || width > options_.max_verify_width ||
        tokens.size() != lanes.size() * static_cast<std::size_t>(width)) {
        throw std::invalid_argument(
            "DeepSeek program: verify of 1..lanes rows of 1..max_verify_width tokens each");
    }
    validate_tokens(tokens);
    const std::int32_t t = b * width;
    std::array<EngramFeeder::Segment, kMaxLanes> segments{};
    auto* words = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < b; ++i) {
        const Lane lane = lanes[static_cast<std::size_t>(i)];
        LaneControl& l  = open_control(lane);
        if (l.position + width > l.reserved ||
            std::count(lanes.begin(), lanes.begin() + i, lane) != 0) {
            throw std::invalid_argument(
                "DeepSeek program: verify rows must be distinct lanes with room for the width");
        }
        const std::span<const std::int32_t> row =
            tokens.subspan(static_cast<std::size_t>(i) * width, static_cast<std::size_t>(width));
        for (std::int32_t j = 0; j < width; ++j) {
            const std::int32_t c             = i * width + j;
            words[c]                         = row[static_cast<std::size_t>(j)];
            words[t + c]                     = static_cast<std::int32_t>(l.position) + j;
            words[std::ptrdiff_t{2} * t + c] = lane;
        }
        segments.at(static_cast<std::size_t>(i)) = EngramFeeder::Segment{l.history, row};
    }
    upload_columns(std::span(segments.data(), static_cast<std::size_t>(b)), t);
    cudaStream_t s                      = device_.stream;
    Graph& graph                        = verify_graphs_[{b, width}];
    const std::function<void()> enqueue = [this, t, s] {
        forward_->layers(t, 0, 0, WindowWrite::Append, s);
        forward_->head(0, t, s);
    };
    // A first-use capture runs before the helper's round starts, outside its layer deadlines.
    prepare(graph, enqueue);
    run_round(b, width, [&] { run(graph, enqueue); });
    CUDA_CHECK(cudaStreamSynchronize(s));
    last_head_columns_ = t;
    verify_lanes_.assign(lanes.begin(), lanes.end());
    verify_tokens_.assign(tokens.begin(), tokens.end());
    verify_width_ = width;
}

void Program::commit_verify(std::span<const std::int32_t> accepted) {
    if (verify_width_ == 0 || accepted.size() != verify_lanes_.size()) {
        throw std::invalid_argument("DeepSeek program: commit_verify needs one count per row");
    }
    const auto b = static_cast<std::int32_t>(accepted.size());
    auto* list   = static_cast<std::int32_t*>(inputs_.data()) +
                   std::ptrdiff_t{kInputRows} * forward_->max_tokens();
    for (std::int32_t i = 0; i < b; ++i) {
        const std::int32_t a = accepted[static_cast<std::size_t>(i)];
        if (a < 1 || a > verify_width_) {
            throw std::invalid_argument("DeepSeek program: accepted columns outside 1..width");
        }
        list[i] = i * verify_width_ + a - 1;
    }
    cudaStream_t s = device_.stream;
    CUDA_CHECK(cudaMemcpyAsync(forward_->buffers().commit_columns.data, list,
                               static_cast<std::size_t>(b) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, s));
    forward_->commit(b * verify_width_, forward_->buffers().commit_columns, b, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (std::int32_t i = 0; i < b; ++i) {
        const auto row =
            std::span<const std::int32_t>(verify_tokens_)
                .subspan(static_cast<std::size_t>(i) * verify_width_,
                         static_cast<std::size_t>(accepted[static_cast<std::size_t>(i)]));
        advance(lanes_[static_cast<std::size_t>(verify_lanes_[static_cast<std::size_t>(i)])], row);
    }
    verify_width_ = 0;
}

void Program::copy_logits(std::int32_t columns, std::span<float> out) {
    if (columns < 1 || columns > last_head_columns_ ||
        out.size() != static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(columns)) {
        throw std::invalid_argument("DeepSeek program: copy_logits outside the head buffer");
    }
    std::size_t at = 0;
    emit_logits(0, columns, [&](std::int64_t, std::span<const float> row) {
        std::copy(row.begin(), row.end(), out.begin() + static_cast<std::ptrdiff_t>(at));
        at += row.size();
    });
}

std::vector<float> Program::score(std::span<const std::int32_t> tokens) {
    if (tokens.size() < 2) {
        throw std::invalid_argument("DeepSeek program: score needs at least two tokens");
    }
    const auto reserve             = static_cast<std::int64_t>(tokens.size());
    const std::optional<Lane> lane = open_lane(reserve, LaneSampling{});
    if (!lane) { throw std::runtime_error("DeepSeek program: no lane or pages free to score"); }
    std::vector<float> result;
    result.reserve(tokens.size() - 1);
    const LogitsSink sink = [&](std::int64_t position, std::span<const float> logits) {
        const auto next = static_cast<std::size_t>(position) + 1;
        if (next >= tokens.size()) { return; }
        double peak = -std::numeric_limits<double>::infinity();
        for (const float z : logits) { peak = std::max(peak, static_cast<double>(z)); }
        double sum = 0.0;
        for (const float z : logits) { sum += std::exp(static_cast<double>(z) - peak); }
        result.push_back(
            static_cast<float>(static_cast<double>(logits[static_cast<std::size_t>(tokens[next])]) -
                               peak - std::log(sum)));
    };
    try {
        append(*lane, tokens.first(tokens.size() - 1),
               Append{.route = AppendRoute::Prefill, .all_logits = true, .logits = &sink});
    } catch (...) {
        close_lane(*lane);
        throw;
    }
    close_lane(*lane);
    return result;
}

void Program::append(Lane lane, std::span<const std::int32_t> tokens, const Append& append) {
    require_no_pending_verify();
    LaneControl& l = open_control(lane);
    if (tokens.empty() || static_cast<std::int64_t>(tokens.size()) > l.reserved - l.position) {
        throw std::invalid_argument(
            "DeepSeek program: the append is empty or exceeds the lane's reservation");
    }
    validate_tokens(tokens);
    if (append.route == AppendRoute::Prefill) {
        const auto chunk = static_cast<std::size_t>(options_.prefill_chunk);
        for (std::size_t first = 0; first < tokens.size(); first += chunk) {
            const std::size_t count = std::min(chunk, tokens.size() - first);
            prefill_forward(lane, tokens.subspan(first, count), append,
                            first + count == tokens.size(), nullptr);
        }
        return;
    }
    // Teacher-forced decode rounds: the sampled token is discarded.
    const Lane rows[] = {lane};
    SampledToken next[1];
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::int64_t position = l.position;
        decode(rows, tokens.subspan(i, 1), next);
        if (append.routes != nullptr) { emit_routes(position, 1, *append.routes); }
        if (append.logits != nullptr && (append.all_logits || i + 1 == tokens.size())) {
            emit_logits(position, 1, *append.logits);
        }
    }
}

std::optional<ExpertHelperMemorySummary> Program::helper_memory() const noexcept {
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (helpers_) {
        const runtime::expert_offload::ExpertHelperMemory m = helpers_->hot().memory();
        return ExpertHelperMemorySummary{.free_at_start_bytes      = m.free_at_start_bytes,
                                         .reserve_bytes            = m.reserve_bytes,
                                         .record_bytes             = m.record_bytes,
                                         .nonrecord_device_bytes   = m.nonrecord_device_bytes,
                                         .cuda_device_bytes        = m.cuda_device_bytes,
                                         .mailbox_host_bytes       = m.mailbox_host_bytes,
                                         .record_counts            = {},
                                         .cuda_panels_in_workspace = false};
    }
#endif
    return std::nullopt;
}

Program::Memory Program::memory() const noexcept {
    return Memory{
        .workspace_bytes      = forward_->workspace_bytes(),
        .state_slot_bytes     = state_->slot_bytes(),
        .state_pool_bytes     = state_->pool_bytes(),
        .lane_bytes           = token_counts_.bytes,
        .expert_device_bytes  = experts_->plan().device_bytes,
        .expert_host_bytes    = experts_->plan().host_bytes,
        .expert_helper_bytes  = experts_->plan().helper_bytes,
        .engram_resident_rows = feeder_->resident_rows(),
        .expert_helper        = helper_memory(),
    };
}

} // namespace ninfer::targets::deepseek_v4_1_flash
