#include "targets/deepseek_v4_1_flash/impl/runtime/program.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {

// Input words per column: token id, position, lane; plus the one commit column.
constexpr std::size_t kInputWords = 3;

ProgramOptions validated(const ProgramOptions& options) {
    if (options.lanes < 1 || options.prefill_chunk < 1 ||
        options.prefill_chunk > kMaxForwardTokens || options.head_columns < 1 ||
        options.head_columns > options.prefill_chunk || options.max_context < 1 ||
        options.max_context > kMaxContext || options.kv_capacity_tokens < options.max_context) {
        throw std::invalid_argument(
            "DeepSeek program: lanes, prefill chunk (1..4096), head columns (1..prefill chunk), "
            "max context (1..1048576) and a KV capacity of at least one max context are required");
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

Program::Program(const LoadedModel& model, const ProgramOptions& options, DeviceContext& device)
    : model_(model), options_(validated(options)), device_(device),
      inputs_((kInputWords * static_cast<std::size_t>(options_.prefill_chunk) + 1) *
              sizeof(std::int32_t)),
      logits_(static_cast<std::size_t>(kVocab) * static_cast<std::size_t>(options_.head_columns) *
              sizeof(float)),
      routes_(static_cast<std::size_t>(kLayers) * kRoutes *
              static_cast<std::size_t>(options_.prefill_chunk) * sizeof(std::int32_t)),
      lanes_(static_cast<std::size_t>(options_.lanes)) {
    device_.bind_to_current_thread();
    feeder_ = std::make_unique<EngramFeeder>(options.engram_tier, model.engram_binding(),
                                             model.engram_hash(), options.engram_ram_bytes,
                                             options.prefill_chunk);
    state_  = std::make_unique<State>(options.lanes, pages_for(options.kv_capacity_tokens),
                                      pages_for(options.max_context));

    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::uint64_t other =
        Forward::workspace_bytes(*state_, options.prefill_chunk, options.head_columns) +
        options.device_reserve_bytes;
    const std::uint64_t budget = free_bytes > other ? free_bytes - other : 0;
    experts_                   = std::make_unique<ExpertPlacement>(
        model.expert_records(), plan_expert_placement(kExpertRouteCounts, budget), device);
    forward_ = std::make_unique<Forward>(model.view(), *experts_, *state_, options.prefill_chunk,
                                         options.head_columns);
}

std::int32_t Program::open_lane() {
    for (std::size_t i = 0; i < lanes_.size(); ++i) {
        if (!lanes_[i].open) {
            lanes_[i] = Lane{.open = true, .position = 0, .history = {}};
            return static_cast<std::int32_t>(i);
        }
    }
    throw std::runtime_error("DeepSeek program: every lane is open");
}

void Program::close_lane(std::int32_t lane) {
    Lane& l = lanes_.at(static_cast<std::size_t>(lane));
    if (!l.open) { throw std::invalid_argument("DeepSeek program: the lane is not open"); }
    state_->release(lane, device_.stream);
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    l = Lane{};
}

std::int64_t Program::position(std::int32_t lane) const {
    return lanes_.at(static_cast<std::size_t>(lane)).position;
}

void Program::append(std::int32_t lane, std::span<const std::int32_t> tokens,
                     const Append& append) {
    if (lane < 0 || lane >= options_.lanes || !lanes_[static_cast<std::size_t>(lane)].open) {
        throw std::invalid_argument("DeepSeek program: append to a lane that is not open");
    }
    Lane& l = lanes_[static_cast<std::size_t>(lane)];
    if (tokens.empty() ||
        static_cast<std::int64_t>(tokens.size()) > options_.max_context - l.position) {
        throw std::invalid_argument("DeepSeek program: the append is empty or exceeds the context");
    }
    for (const std::int32_t token : tokens) {
        if (token < 0 || token >= kVocab) {
            throw std::invalid_argument("DeepSeek program: token id outside the vocabulary");
        }
    }
    if (!state_->reserve(lane, l.position + static_cast<std::int64_t>(tokens.size()),
                         device_.stream)) {
        throw std::runtime_error("DeepSeek program: the KV pool cannot hold the append");
    }
    const std::size_t step =
        append.route == AppendRoute::Decode ? 1 : static_cast<std::size_t>(options_.prefill_chunk);
    for (std::size_t first = 0; first < tokens.size(); first += step) {
        const std::size_t count = std::min(step, tokens.size() - first);
        Append part             = append;
        // Only the last forward of an append owes the last position's logits.
        if (!append.all_logits && first + count < tokens.size()) { part.logits = nullptr; }
        forward(lane, tokens.subspan(first, count),
                append.route == AppendRoute::Decode ? WindowWrite::Append : WindowWrite::Stage,
                part);
    }
}

void Program::forward(std::int32_t lane, std::span<const std::int32_t> tokens, WindowWrite window,
                      const Append& append) {
    Lane& l               = lanes_[static_cast<std::size_t>(lane)];
    const auto t          = static_cast<std::int32_t>(tokens.size());
    cudaStream_t s        = device_.stream;
    ForwardBuffers& b     = forward_->buffers();
    const std::int64_t p0 = l.position;
    const auto start      = static_cast<std::int32_t>(p0);

    // Engram rows, then the inputs, from pinned host memory. The previous forward has completed,
    // so neither staging is still being read.
    feeder_->gather(l.history, tokens);
    auto* words = static_cast<std::int32_t*>(inputs_.data());
    for (std::int32_t i = 0; i < t; ++i) {
        words[i]                         = tokens[static_cast<std::size_t>(i)];
        words[t + i]                     = start + i;
        words[std::ptrdiff_t{2} * t + i] = lane;
    }
    words[std::ptrdiff_t{3} * t]   = t - 1;
    const std::size_t column_bytes = static_cast<std::size_t>(t) * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(b.token_ids.data, words, column_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(
        cudaMemcpyAsync(b.positions.data, words + t, column_bytes, cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(b.lanes.data, words + std::ptrdiff_t{2} * t, column_bytes,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(b.commit_column.data, words + std::ptrdiff_t{3} * t,
                               sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
    const std::span<const std::uint8_t> rows = feeder_->staging();
    const std::size_t layer_bytes            = rows.size() / 2;
    CUDA_CHECK(cudaMemcpyAsync(b.engram_rows[0].data, rows.data(), layer_bytes,
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(b.engram_rows[1].data, rows.data() + layer_bytes, layer_bytes,
                               cudaMemcpyHostToDevice, s));

    forward_->layers(t, lane, start, window, s);

    if (append.routes != nullptr) {
        // Layer L's ids lie at element L * route_stride() of the route buffer.
        const std::size_t width = static_cast<std::size_t>(kRoutes) * t * sizeof(std::int32_t);
        CUDA_CHECK(cudaMemcpy2DAsync(routes_.data(), width, b.route_ids.data,
                                     static_cast<std::size_t>(forward_->route_stride()) *
                                         sizeof(std::int32_t),
                                     width, kLayers, cudaMemcpyDeviceToHost, s));
    }
    if (append.logits != nullptr) {
        const std::int32_t first = append.all_logits ? 0 : t - 1;
        for (std::int32_t c = first; c < t; c += forward_->head_columns()) {
            const std::int32_t count = std::min(forward_->head_columns(), t - c);
            forward_->head(c, count, s);
            CUDA_CHECK(cudaMemcpyAsync(logits_.data(), b.logits.data,
                                       static_cast<std::size_t>(kVocab) * count * sizeof(float),
                                       cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            const auto* host = static_cast<const float*>(logits_.data());
            for (std::int32_t j = 0; j < count; ++j) {
                (*append.logits)(p0 + c + j, {host + static_cast<std::size_t>(j) * kVocab,
                                              static_cast<std::size_t>(kVocab)});
            }
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (append.routes != nullptr) {
        (*append.routes)(p0, t,
                         {static_cast<const std::int32_t*>(routes_.data()),
                          static_cast<std::size_t>(kLayers) * kRoutes * t});
    }

    l.position = p0 + t;
    for (const std::int32_t token : tokens) { l.history.push_back(token); }
    constexpr auto kHistory = static_cast<std::size_t>(kEngramMaxNgram - 1);
    if (l.history.size() > kHistory) {
        l.history.erase(l.history.begin(), l.history.end() - static_cast<std::ptrdiff_t>(kHistory));
    }
}

Program::Memory Program::memory() const noexcept {
    return Memory{
        .workspace_bytes      = forward_->workspace_bytes(),
        .state_slot_bytes     = state_->slot_bytes(),
        .state_pool_bytes     = state_->pool_bytes(),
        .expert_device_bytes  = experts_->plan().device_bytes,
        .expert_host_bytes    = experts_->plan().host_bytes,
        .engram_resident_rows = feeder_->resident_rows(),
    };
}

} // namespace ninfer::targets::deepseek_v4_1_flash
