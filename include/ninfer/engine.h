#pragma once

#include "ninfer/types.h"

#include <chrono>
#include <memory>
#include <span>

namespace ninfer {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] std::span<const TokenId> token_ids() const;
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;

    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input) const;

    // Raw token input is retained for parity tools and repeatable performance measurement.
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true) const;

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input) const;
    [[nodiscard]] PromptCapabilities prompt_capabilities() const;
    // Requires both a target implementing context checkpoints and an enabled reuse/DFlash mode.
    [[nodiscard]] bool context_checkpoint_capture_available(bool allow_prefix_reuse) const;
    // The exact bytes a vocabulary token decodes to, special tokens included. One token may hold a
    // partial UTF-8 sequence. Throws std::out_of_range for an id outside the vocabulary.
    [[nodiscard]] std::string token_bytes(TokenId token) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Establishes queue membership synchronously. Delivery intent is fixed before queue
    // membership; terminal-only requests do not publish per-round OutputDelta events,
    // but may use an OutputSink for host-only recovery diagnostics. Destroying
    // an unconsumed handle cancels its request; wait() owns result consumption and may run
    // independently from GPU execution.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputDelivery delivery                                = OutputDelivery::TerminalOnly,
           std::chrono::steady_clock::time_point pending_deadline = {},
           HostInputLease host_input                              = {});

    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    // Teacher-forced next-token NLL over a prepared token sequence. Does not sample, decode,
    // or change generate/serve graphs. Used by the perplexity tool and by real tests that
    // measure the logit gap between two candidate tokens.
    [[nodiscard]] ScoreResult score(PreparedPrompt prompt, ScoreOptions options = {});

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;

    // Concurrent control and observation for the serving process. Taking observations drains
    // the bounded handoff; the serving reporter is its sole consumer. Overflow is reported in
    // RuntimeStats.
    [[nodiscard]] PrefillChunkUpdate set_prefill_chunk(std::uint32_t tokens);
    [[nodiscard]] std::uint32_t effective_prefill_chunk() const;
    [[nodiscard]] std::vector<PrefillStepObservation> take_prefill_steps();
    [[nodiscard]] ServingLatency take_serving_latency();
    // Reports worker availability without waiting for GPU execution or cache-tier cleanup.
    [[nodiscard]] bool available() const;
    void reset_memory_peaks() noexcept;

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace ninfer
