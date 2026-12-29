#include "targets/qwen3_6/impl/frontend/token_masks.h"
#include "core/device.h"
#include "core/device_copy.h"
#include "core/nvtx.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::targets::qwen3_6 {
namespace {

// Grammar and recovery exclusions share one eligibility domain. A budget close
// must not become an empty domain after those independent exclusions compose.
void validate_budget_domain(const OutputSession& output, const ops::SamplingConfig& config,
                            const std::uint32_t* words, std::size_t nodes,
                            std::size_t token_domain) {
    if (output.reasoning_limit_stats().budget_tokens == 0) { return; }
    const std::size_t word_count = (token_domain + 31) / 32;
    for (std::size_t node = 0; node < nodes; ++node) {
        bool eligible = false;
        for (std::size_t index = 0; index < word_count && !eligible; ++index) {
            std::uint32_t word = words[node * word_count + index];
            if (index + 1 == word_count && token_domain % 32 != 0) {
                word &= (std::uint32_t{1} << (token_domain % 32)) - 1U;
            }
            for (std::int32_t i = 0; i < std::min(config.suppressed_token_count,
                                                  ops::SamplingConfig::kMaximumSuppressedTokens);
                 ++i) {
                const auto token = config.suppressed_tokens[i];
                if (token >= 0 && static_cast<std::size_t>(token) / 32 == index) {
                    word &= ~(std::uint32_t{1} << (static_cast<unsigned>(token) % 32));
                }
            }
            eligible = word != 0;
        }
        if (!eligible) {
            throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                               "reasoning-limit intervention has no eligible target token");
        }
    }
}

} // namespace

TokenMaskResult fill_token_mask_row(const OutputSession& output, const ops::SamplingConfig& config,
                                    std::span<const TokenId> tokens,
                                    std::span<const std::int32_t> parents,
                                    std::span<std::uint32_t> words, std::size_t token_domain) {
    const std::size_t word_count = (token_domain + 31) / 32;
    if (token_domain == 0 || tokens.empty() || parents.size() != tokens.size() ||
        words.size() != tokens.size() * word_count) {
        throw std::invalid_argument("invalid token mask row shape");
    }
    const auto fill_prefix = [&](std::size_t count) {
        output.fill_token_masks(tokens.first(count), parents.first(count),
                                words.first(count * word_count));
        validate_budget_domain(output, config, words.data(), count, token_domain);
    };
    try {
        fill_prefix(tokens.size());
        return {.safe_columns = tokens.size()};
    } catch (const RequestError&) {
        for (std::size_t count = 1; count <= tokens.size(); ++count) {
            try {
                fill_prefix(count);
            } catch (const RequestError&) {
                const auto error = std::current_exception();
                const auto safe  = count - 1;
                // A failing batch fill may have partially overwritten earlier masks.
                if (safe != 0) { fill_prefix(safe); }
                std::fill(words.begin() + static_cast<std::ptrdiff_t>(safe * word_count),
                          words.end(), ~std::uint32_t{0});
                return {.safe_columns = safe, .error = error};
            }
        }
        throw std::logic_error("token mask constraint failure did not reproduce on its prefix");
    }
}

TokenMaskExchange::TokenMaskExchange(Tensor masks, Tensor sampling, Tensor nodes,
                                     cudaStream_t compute, std::size_t token_domain,
                                     TokenMaskCopies copies,
                                     std::atomic<std::uint64_t>* completed_rows)
    : masks_(masks), sampling_(sampling), nodes_(nodes), token_domain_(token_domain),
      copies_(copies), completed_rows_(completed_rows), words_((token_domain + 31) / 32),
      width_(masks.ne[1]), capacity_(masks.ne[2]), host_masks_(masks.bytes()),
      host_sampling_(sampling.bytes()), host_ids_(width_ * capacity_ * sizeof(TokenId)),
      host_parents_(width_ * capacity_ * sizeof(std::int32_t)),
      host_counts_(capacity_ * sizeof(std::int32_t)) {
    if (words_ == 0 || masks.dtype != DType::I32 ||
        static_cast<std::size_t>(masks.ne[0]) != words_ || !masks.is_contiguous() || width_ == 0 ||
        capacity_ == 0 || sampling.bytes() < capacity_ * sizeof(ops::SamplingConfig) ||
        nodes.dtype != DType::I32 || nodes.ne[0] != static_cast<std::int64_t>(width_) ||
        nodes.ne[1] != static_cast<std::int64_t>(capacity_) || nodes.ne[2] != 2 ||
        !nodes.is_contiguous()) {
        throw std::invalid_argument("invalid tool mask exchange storage");
    }
    outputs_.resize(capacity_, nullptr);
    configs_.resize(capacity_);
    results_.resize(capacity_);
    (void)nvtx::registered_message(nvtx::Name::TokenGrammarMasks);
    std::fill_n(static_cast<std::uint32_t*>(host_masks_.data()), masks.bytes() / 4,
                ~std::uint32_t{0});
    // Fixed-size readbacks include padding outside the topology's active nodes.
    CUDA_CHECK(cudaMemsetAsync(nodes_.data, 0, nodes_.bytes(), compute));
    CUDA_CHECK(cudaEventCreateWithFlags(&candidates_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&masks_ready_, cudaEventDisableTiming));
}

TokenMaskExchange::~TokenMaskExchange() {
    // The owner drains every submission stream before any bound session or exchange dies.
    if (masks_ready_) { (void)cudaEventDestroy(masks_ready_); }
    if (candidates_ready_) { (void)cudaEventDestroy(candidates_ready_); }
}

void TokenMaskExchange::bind(std::span<const OutputSession* const> outputs,
                             std::span<const ops::SamplingConfig> sampling) {
    if (outputs.empty() || outputs.size() > capacity_ || outputs.size() != sampling.size()) {
        throw std::invalid_argument("invalid tool mask batch bindings");
    }
    outputs_.assign(outputs.begin(), outputs.end());
    configs_.assign(sampling.begin(), sampling.end());
    results_.assign(outputs.size(), TokenMaskResult{});
    error_ = {};
}

std::uint32_t* TokenMaskExchange::host_mask(std::size_t row) const {
    return static_cast<std::uint32_t*>(host_masks_.data()) + row * width_ * words_;
}

const std::uint32_t* TokenMaskExchange::device_mask(std::size_t row) const {
    return static_cast<const std::uint32_t*>(masks_.data) + row * width_ * words_;
}

void TokenMaskExchange::copy(void* destination, const void* source, std::size_t bytes,
                             cudaMemcpyKind kind, cudaStream_t stream) const {
    if (copies_ == TokenMaskCopies::Kernel) {
        copy_device_rows_async(destination, bytes, source, bytes, bytes, 1, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, kind, stream));
    }
}

ops::SamplingConfig TokenMaskExchange::root(std::size_t row, cudaStream_t stream) {
    auto config                        = configs_.at(row);
    config.allowed_token_words         = nullptr;
    config.allowed_token_column_stride = 0;
    if (outputs_[row] && outputs_[row]->has_token_masks()) {
        const std::array<TokenId, 1> token{0};
        const std::array<std::int32_t, 1> parent{-1};
        outputs_[row]->fill_token_masks(token, parent, {host_mask(row), words_});
        validate_budget_domain(*outputs_[row], config, host_mask(row), 1, token_domain_);
        copy(const_cast<std::uint32_t*>(device_mask(row)), host_mask(row),
             words_ * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream);
        config.allowed_token_words = device_mask(row);
    }
    return config;
}

TokenMaskExchange::Submission TokenMaskExchange::enqueue(const Tensor& ids, const Tensor* parents,
                                                         const Tensor& valid_columns,
                                                         cudaStream_t compute, cudaStream_t host) {
    cudaStream_t stream = host;
    const auto batch    = static_cast<std::size_t>(ids.ne[1]);
    const auto width    = static_cast<std::size_t>(ids.ne[0]);
    if (width > width_ || batch > capacity_ || ids.dtype != DType::I32 ||
        valid_columns.dtype != DType::I32 || valid_columns.ne[0] != ids.ne[1]) {
        throw std::invalid_argument("invalid speculative tool mask inputs");
    }
    // Target compute proceeds while the host matcher runs; only sampling joins.
    CUDA_CHECK(cudaEventRecord(candidates_ready_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(stream, candidates_ready_, 0));
    // Captured graphs must not store per-launch stack addresses. Shape-specific
    // copies pack into device staging at the fixed max-width pitch; counts delimit
    // valid nodes at replay. Only fixed-size 1D copies cross to host memory.
    const std::size_t plane = width_ * capacity_ * sizeof(std::int32_t);
    auto* staged_ids        = static_cast<std::uint8_t*>(nodes_.data);
    // Frontier-profile graph updates may relocate source panels. CUDA rejects
    // some 2D memcpy parameter updates; row-wise 1D nodes support those updates.
    // Batch and width are fixed within each graph topology.
    for (std::size_t row = 0; row < batch; ++row) {
        copy(staged_ids + row * width_ * sizeof(TokenId),
             static_cast<const std::uint8_t*>(ids.data) + row * ids.nb[1], width * sizeof(TokenId),
             cudaMemcpyDeviceToDevice, stream);
    }
    copy(host_ids_.data(), staged_ids, plane, cudaMemcpyDeviceToHost, stream);
    if (parents) {
        for (std::size_t row = 0; row < batch; ++row) {
            copy(staged_ids + plane + row * width_ * sizeof(std::int32_t),
                 static_cast<const std::uint8_t*>(parents->data) + row * parents->nb[1],
                 width * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream);
        }
        copy(host_parents_.data(), staged_ids + plane, plane, cudaMemcpyDeviceToHost, stream);
    }
    // tree_ is engine-wide for a graph family, but cannot be assigned at capture
    // and assumed to change at replay. Encode it into the callback identity.
    const auto chain_callback = +[](void* opaque) {
        auto& self = *static_cast<TokenMaskExchange*>(opaque);
        self.tree_ = false;
        match(opaque);
    };
    const auto tree_callback = +[](void* opaque) {
        auto& self = *static_cast<TokenMaskExchange*>(opaque);
        self.tree_ = true;
        match(opaque);
    };
    copy(host_counts_.data(), valid_columns.data, batch * sizeof(std::int32_t),
         cudaMemcpyDeviceToHost, stream);
    CUDA_CHECK(cudaLaunchHostFunc(stream, parents ? tree_callback : chain_callback, this));
    // Rows are contiguous at the fixed max-width pitch; a topology uploads only its
    // own batch. Rows without a grammar are uploaded but never read. A kernel also leaves out the
    // columns beyond the topology's width.
    const std::size_t column_bytes = words_ * sizeof(std::uint32_t);
    if (copies_ == TokenMaskCopies::Kernel) {
        copy_device_rows_async(masks_.data, width_ * column_bytes, host_masks_.data(),
                               width_ * column_bytes, width * column_bytes, batch, stream);
    } else {
        copy(masks_.data, host_masks_.data(), batch * width_ * column_bytes, cudaMemcpyHostToDevice,
             stream);
    }
    copy(sampling_.data, host_sampling_.data(), batch * sizeof(ops::SamplingConfig),
         cudaMemcpyHostToDevice, stream);
    CUDA_CHECK(cudaEventRecord(masks_ready_, stream));
    return {static_cast<const ops::SamplingConfig*>(sampling_.data), masks_ready_};
}

void CUDART_CB TokenMaskExchange::match(void* opaque) noexcept {
    auto& self = *static_cast<TokenMaskExchange*>(opaque);
    try {
        self.fill();
    } catch (...) {
        self.error_ = std::current_exception();
        // CUDA cannot be aborted from a host node. Finish the round safely with
        // nonempty domains, then fail before any candidate can be published.
        auto* configs = static_cast<ops::SamplingConfig*>(self.host_sampling_.data());
        for (std::size_t row = 0; row < self.configs_.size(); ++row) {
            configs[row]                             = self.configs_[row];
            configs[row].allowed_token_words         = nullptr;
            configs[row].allowed_token_column_stride = 0;
        }
    }
}

void TokenMaskExchange::fill() {
    nvtx::ScopedRange range(nvtx::Name::TokenGrammarMasks, nvtx::Category::Control,
                            outputs_.size());
    auto* configs      = static_cast<ops::SamplingConfig*>(host_sampling_.data());
    const auto* counts = static_cast<const std::int32_t*>(host_counts_.data());
    const auto* ids    = static_cast<const TokenId*>(host_ids_.data());
    auto* parents      = static_cast<std::int32_t*>(host_parents_.data());
    for (std::size_t row = 0; row < outputs_.size(); ++row) {
        configs[row] = configs_[row];
        if (counts[row] < 1 || static_cast<std::size_t>(counts[row]) > width_) {
            throw std::logic_error("invalid token grammar verification node count");
        }
        const auto count = static_cast<std::size_t>(counts[row]);
        results_[row]    = {.safe_columns = count};
        // A caller without a session may supply a one-shot root mask. Its row must
        // have one valid column; only sessions can extend a policy over a prefix.
        if (!outputs_[row] || !outputs_[row]->has_token_masks()) { continue; }
        if (!tree_) {
            for (std::size_t node = 0; node < count; ++node) {
                parents[row * width_ + node] = static_cast<std::int32_t>(node) - 1;
            }
        }
        std::fill_n(host_mask(row), width_ * words_, ~std::uint32_t{0});
        results_[row] = fill_token_mask_row(
            *outputs_[row], configs[row], {ids + row * width_, count},
            {parents + row * width_, count}, {host_mask(row), count * words_}, token_domain_);
        configs[row].allowed_token_words         = device_mask(row);
        configs[row].allowed_token_column_stride = static_cast<std::int32_t>(words_);
        if (completed_rows_) { completed_rows_->fetch_add(1, std::memory_order_relaxed); }
    }
}

std::span<const TokenMaskResult> TokenMaskExchange::results() const {
    if (error_) { std::rethrow_exception(error_); }
    return results_;
}

void TokenMaskExchange::rethrow_error() const {
    for (const auto& result : results()) {
        if (result.error) { std::rethrow_exception(result.error); }
    }
}

} // namespace ninfer::targets::qwen3_6
