#pragma once

// Small fixed-capacity request scheduling and batched decode execution for every backend.

#include "ninfer/types.h"
#include "runtime/contract/answer_cycle.h"
#include "runtime/contract/content_close.h"
#include "runtime/contract/generation_recovery.h"
#include "runtime/contract/published_output.h"
#include "runtime/contract/reasoning_recovery.h"
#include "runtime/contract/short_loop.h"
#include "runtime/contract/types.h"
#include "runtime/engine/admission_policy.h"
#include "runtime/engine/kv_pressure_policy.h"
#include "runtime/engine/recovery_prefill.h"
#include "runtime/engine/request_memory.h"
#include "runtime/generation/generation_budget.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::runtime {

namespace detail {

// Runs one step of failure or shutdown cleanup and discards the step's own exception. Callers use
// it only where an outcome is already decided: a primary exception is propagating to its owner,
// or the caller is noexcept (abort, shutdown, worker teardown). A secondary failure there must
// not replace the primary error or skip the later steps that release claims, lanes, and waiting
// requests.
template <class Step>
void run_secondary_cleanup(Step&& step) noexcept {
    try {
        std::forward<Step>(step)();
        // NOLINTNEXTLINE(bugprone-empty-catch): secondary cleanup failure; see above.
    } catch (...) {}
}

// The error a request publishes for a failure of the Engine, whether its own step or another
// request's hit it: a helper data fault becomes the typed request error that serving maps, every
// other failure stays as thrown.
[[nodiscard]] inline std::exception_ptr
published_engine_failure(const std::exception_ptr& error) noexcept {
    try {
        std::rethrow_exception(error);
    } catch (const ExpertHelperDataFault& fault) {
        return std::make_exception_ptr(
            RequestError(RequestErrorKind::ExpertHelperFault, fault.what()));
    } catch (...) { return error; }
}

} // namespace detail

template <class Instance>
class ConcurrentExecutor;

namespace detail {

// A frontend's generation-recovery vocabulary. A frontend without generation recovery
// (supports_generation_recovery false) never provides a recovery context, so the executor's
// recovery paths are compiled out and Context only names the absent value.
template <class Frontend, bool = Frontend::supports_generation_recovery>
struct RecoveryVocabulary {
    using Context = typename Frontend::RecoveryContext;
    using Notice  = typename Frontend::RecoveryNotice;
};

template <class Frontend>
struct RecoveryVocabulary<Frontend, false> {
    struct Context {};

    using Notice = void;
};

} // namespace detail

// Plants one queued retry and lets the worker run start_generation_recovery for
// the script selected on the probe program. Production has no other caller.
template <class ProbeInstance>
int drive_scripted_recovery(ConcurrentExecutor<ProbeInstance>& executor);

template <class Instance>
class ConcurrentExecutor {
    struct Request;

public:
    using Package  = typename Instance::Package;
    using Program  = typename Package::Program;
    using BasePlan = typename Package::RequestBasePlan;
    using Plan     = typename Package::RequestPlan;
    using Clock    = std::chrono::steady_clock;
    // The target's frontend vocabulary: prompts, output sessions and generation recovery.
    using Frontend                            = typename Package::Frontend;
    using PreparedPrompt                      = typename Frontend::PreparedPrompt;
    using OutputSession                       = typename Frontend::OutputSession;
    static constexpr bool kGenerationRecovery = Frontend::supports_generation_recovery;
    static constexpr bool kContentLoopToolCall =
        requires(OutputSession& output) { output.arm_content_loop_tool_call(std::uint32_t{}); };
    // A frontend that can resume an attempt from a prefix of its tokens lets short loops be cut.
    static constexpr bool kShortLoopCuts = requires(const Frontend& frontend,
                                                    const OutputSession& output) {
        frontend.continue_generation(std::vector<TokenId>{}, std::vector<TokenId>{}, output, false);
    };
    // A frontend that can hide a reasoning close in answer text has the text after it withheld
    // here.
    static constexpr bool kHiddenContentCloses =
        requires(OutputSession& output) { output.take_content_close_update(); };
    using RecoveryContext = typename detail::RecoveryVocabulary<Frontend>::Context;
    using RecoveryNotice  = typename detail::RecoveryVocabulary<Frontend>::Notice;

    ConcurrentExecutor(Instance& instance, const EngineOptions& options,
                       ReasoningLimitAction reasoning_limit_action = ReasoningLimitAction::Close)
        : instance_(instance), max_concurrency_(options.max_concurrency),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          admission_capacity_(instance.program->admission_capacity()),
          context_capacity_(options.max_context), load_progress_(options.load_progress),
          // Without a recovery vocabulary there is no retry for a detected cycle to escape to.
          generation_recovery_(kGenerationRecovery && options.generation_recovery),
          reasoning_limit_action_(reasoning_limit_action),
          shared_prefill_(options.mixed_forward != 0),
          mixed_forward_rounds_(options.mixed_forward_rounds),
          mixed_forward_min_tokens_(options.mixed_forward_min_tokens),
          chunked_execution_(instance.program->chunked_execution_enabled()),
          kv_pressure_(options.max_concurrency, max_outstanding_) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            options.max_pending_requests == 0 || pending_timeout_.count() <= 0 ||
            mixed_forward_rounds_ == 0) {
            throw std::invalid_argument("concurrent executor bounds are invalid");
        }
        if (admission_capacity_.active_lanes != max_concurrency_ ||
            admission_capacity_.main_kv_pages == 0) {
            throw std::logic_error("target admission capacity does not match the Engine");
        }
        completion_cohort_.reserve(max_concurrency_);
        publish_runtime_stats();
        // The worker issues all model CUDA work; bind it to the Engine device before the first
        // request so a non-zero --device never falls back to the thread-default device 0.
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_ =
            std::thread([this, device = options.device, startup = std::move(startup)]() mutable {
                try {
                    if constexpr (requires { instance_.bind_worker_device(device); }) {
                        instance_.bind_worker_device(device);
                    } else {
                        const cudaError_t bound = cudaSetDevice(device);
                        if (bound != cudaSuccess) {
                            throw std::runtime_error(
                                std::string("Engine worker cudaSetDevice failed: ") +
                                cudaGetErrorString(bound));
                        }
                    }
                    startup.set_value();
                } catch (...) {
                    startup.set_exception(std::current_exception());
                    return;
                }
                worker_loop();
            });
        try {
            started.get();
        } catch (...) {
            worker_.join();
            throw;
        }
    }

    ~ConcurrentExecutor() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        signal_control(true);
        if (worker_.joinable()) { worker_.join(); }
    }

    ConcurrentExecutor(const ConcurrentExecutor&)            = delete;
    ConcurrentExecutor& operator=(const ConcurrentExecutor&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            ConcurrentExecutor* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(ConcurrentExecutor& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) { owner_->abandon_request(request_); }
            request_.reset();
            owner_ = nullptr;
        }

        ConcurrentExecutor* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class ConcurrentExecutor;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputDelivery delivery,
                      Clock::time_point pending_deadline = {}, HostInputLease host_input = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        std::uint64_t request_id = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ >= max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            ++outstanding_;
            request_id = next_request_id_++;
        }

        std::shared_ptr<Request> request;
        try {
            auto output = [&] {
                if constexpr (kGenerationRecovery) {
                    return instance_.loaded->frontend.make_output_session(
                        prompt, options.stop, options.output, generation_recovery_, nullptr,
                        reasoning_limit_action_);
                } else {
                    return instance_.loaded->frontend.make_output_session(prompt, options.stop,
                                                                          options.output);
                }
            }();
            configure_output_suppression(output, options.execution,
                                         !output.model_stop_tokens_allowed());
            request = std::make_shared<Request>(request_id, std::move(prompt), std::move(output),
                                                prompt_summary, prepare_seconds, std::move(options),
                                                delivery, pending_deadline, submitted,
                                                std::move(host_input), generation_recovery_);
            if (request->options.output.thinking_token_budget &&
                reasoning_limit_action_ == ReasoningLimitAction::Retry) {
                if constexpr (kGenerationRecovery) {
                    request->recovery_context = request->output.generation_recovery_context();
                }
                if (!request->recovery_context) {
                    throw std::invalid_argument(
                        "reasoning-limit retry requires a text-only thinking chat prompt");
                }
            }
            configure_publication_accounting(*request, request->output);
            request->base_plan.emplace(
                instance_.program->plan_request_base(request->prompt, request->options.execution));
            if (chunked_execution_) {
                auto prompt_bound = request->base_plan->summary().prompt_tokens;
                const bool retry_enabled =
                    !request->options.output.raw && request->recovery_context &&
                    (generation_recovery_ ||
                     (request->options.output.thinking_token_budget &&
                      reasoning_limit_action_ == ReasoningLimitAction::Retry));
                if constexpr (kGenerationRecovery) {
                    if (retry_enabled) {
                        const bool may_force_close =
                            request->options.output.thinking_token_budget &&
                            reasoning_limit_action_ == ReasoningLimitAction::Close;
                        const auto attempts =
                            !generation_recovery_ ? maximum_recovery_attempts()
                            : may_force_close ? request->recovery_context->attempt_bound()
                                              : request->recovery_context->uncapped_attempt_bound();
                        prompt_bound = instance_.loaded->frontend.recovery_prompt_token_bound(
                            request->prompt, *request->recovery_context, attempts);
                    }
                }
                request->completion_resources =
                    instance_.program->completion_resources(*request->base_plan, prompt_bound);
            }
        } catch (...) {
            release_reserved_capacity();
            throw;
        }

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                --outstanding_;
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            request->queue_order = next_queue_order_++;
            pending_.push_back(request);
            published_waiting_requests_.store(static_cast<std::uint32_t>(pending_.size()),
                                              std::memory_order_relaxed);
        }
        signal_control();
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        MemorySummary out                      = instance_.program->memory_summary();
        out.request_transient                  = instance_.request_memory.summary();
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        out.kv_capacity_page_groups            = resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.kv_capacity_headroom_bytes         = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        return out;
    }

    [[nodiscard]] ScoreResult score(PreparedPrompt prompt, ScoreOptions options = {}) {
        std::scoped_lock execution_lock(execution_mutex_);
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ != 0 || copy_hold_ || prefill_lane_) {
                throw RequestError(RequestErrorKind::Overloaded, "score requires an idle Engine");
            }
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) {
                    throw RequestError(RequestErrorKind::Overloaded,
                                       "score requires an idle Engine");
                }
            }
        }

        ResolvedExecutionOptions execution;
        execution.sampling.temperature    = 0.0F;
        execution.requested_output_tokens = std::max(1u, prompt.summary().prompt_tokens);
        execution.allow_prefix_reuse      = false;
        BasePlan base                     = instance_.program->plan_request_base(prompt, execution);
        Plan plan = instance_.program->plan_request_for_lane(0, prompt, base);
        const RequestPlanSummary summary = plan.summary();
        instance_.request_memory.activate(summary.transient_bytes, summary.transient_alignment);
        try {
            ScoreResult result = instance_.program->score(
                std::move(prompt), std::move(plan), instance_.request_memory.region(), options);
            instance_.request_memory.deactivate();
            return result;
        } catch (const std::invalid_argument&) {
            // The target refused the options before it ran anything.
            instance_.request_memory.deactivate();
            throw;
        } catch (...) {
            instance_.request_memory.deactivate();
            const std::exception_ptr error = std::current_exception();
            if (!is_request_local_error(error)) {
                {
                    std::lock_guard lock(queue_mutex_);
                    failed_        = true;
                    score_failure_ = error;
                }
                // The worker owns the shutdown of the tiers and ends itself.
                signal_control();
            }
            std::rethrow_exception(detail::published_engine_failure(error));
        }
    }

    [[nodiscard]] bool available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        const auto disk = instance_.program->try_kv_disk_snapshot();
        RuntimeStats out;
        {
            std::lock_guard lock(stats_mutex_);
            if (disk) { note_kv_disk_snapshot_locked(*disk); }
            out = published_stats_;
            copy_kv_disk_stats(out, latest_disk_stats_);
        }
        out.waiting_requests = published_waiting_requests_.load(std::memory_order_relaxed);
        out.computed_prefill_tokens =
            published_computed_prefill_tokens_.load(std::memory_order_relaxed);
        out.committed_decode_tokens =
            published_committed_decode_tokens_.load(std::memory_order_relaxed);
        out.decode_rounds       = published_decode_rounds_.load(std::memory_order_relaxed);
        out.decode_row_rounds   = published_decode_row_rounds_.load(std::memory_order_relaxed);
        out.mixed_decode_rounds = published_mixed_decode_rounds_.load(std::memory_order_relaxed);
        out.widest_decode_round_tokens =
            published_widest_decode_round_tokens_.load(std::memory_order_relaxed);
        // Background spill changes tier counters while the scheduler sleeps idle, so observers
        // read the RAM tier live and the disk tier whenever its index lock is free.
        assign_kv_ram_stats(out, instance_.program->kv_ram_snapshot());
        if constexpr (requires { instance_.program->engram_stats(); }) {
            out.engram = instance_.program->engram_stats();
        }
        if constexpr (requires { instance_.program->expert_helper_faults(); }) {
            out.expert_helper_faults = instance_.program->expert_helper_faults();
        }
        return out;
    }

    void reset_memory_peaks() noexcept {
        // Only acquiring the execution mutex can throw (std::system_error); a peak reset is a
        // diagnostic request that is skipped rather than allowed to terminate the caller.
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
            instance_.request_memory.reset_peak();
            // NOLINTNEXTLINE(bugprone-empty-catch): a skipped diagnostic reset; see above.
        } catch (const std::system_error&) {}
    }

private:
    void publish_hot_runtime_counters() noexcept {
        published_computed_prefill_tokens_.store(cumulative_stats_.computed_prefill_tokens,
                                                 std::memory_order_relaxed);
        published_committed_decode_tokens_.store(cumulative_stats_.committed_decode_tokens,
                                                 std::memory_order_relaxed);
        published_decode_rounds_.store(cumulative_stats_.decode_rounds, std::memory_order_relaxed);
        published_decode_row_rounds_.store(cumulative_stats_.decode_row_rounds,
                                           std::memory_order_relaxed);
        published_mixed_decode_rounds_.store(cumulative_stats_.mixed_decode_rounds,
                                             std::memory_order_relaxed);
        published_widest_decode_round_tokens_.store(cumulative_stats_.widest_decode_round_tokens,
                                                    std::memory_order_relaxed);
    }

    static void assign_kv_ram_stats(RuntimeStats& out, const auto& ram) noexcept {
        out.kv_ram_captures                 = ram.captures;
        out.kv_ram_restores                 = ram.restores;
        out.kv_ram_evictions                = ram.evictions;
        out.kv_ram_drops                    = ram.drops;
        out.kv_ram_save_seconds             = ram.save_seconds;
        out.kv_ram_load_seconds             = ram.load_seconds;
        out.kv_ram_capacity_bytes           = ram.capacity_bytes;
        out.kv_ram_used_bytes               = ram.used_bytes;
        out.kv_ram_entry_count              = ram.entry_count;
        out.kv_ram_system_prompt_limit      = ram.system_prompt_limit;
        out.kv_ram_system_prompt_entries    = ram.system_prompt_entries;
        out.kv_ram_system_prompt_used_bytes = ram.system_prompt_used_bytes;
        out.kv_ram_system_prompt_restores   = ram.system_prompt_restores;
        out.kv_ram_system_prompt_evictions  = ram.system_prompt_evictions;
    }

    static void assign_kv_disk_stats(RuntimeStats& out, const auto& disk) noexcept {
        out.kv_disk_captures              = disk.captures;
        out.kv_disk_restores              = disk.restores;
        out.kv_disk_evictions             = disk.evictions;
        out.kv_disk_drops                 = disk.drops;
        out.kv_disk_drop_reasons          = disk.drop_reasons;
        out.kv_disk_save_seconds          = disk.save_seconds;
        out.kv_disk_load_seconds          = disk.load_seconds;
        out.kv_disk_capacity_bytes        = disk.capacity_bytes;
        out.kv_disk_used_bytes            = disk.used_bytes;
        out.kv_disk_entry_count           = disk.entry_count;
        out.kv_disk_spill_active          = disk.spill_active;
        out.kv_disk_defrag_active         = disk.defrag_active;
        out.kv_disk_storage_bytes         = disk.storage_bytes;
        out.kv_disk_restore_active        = disk.restore_active;
        out.kv_disk_pending_jobs          = disk.pending_jobs;
        out.kv_disk_spill_elapsed_seconds = disk.spill_elapsed_seconds;
    }

    static void copy_kv_disk_stats(RuntimeStats& out, const RuntimeStats& in) noexcept {
        out.kv_disk_captures              = in.kv_disk_captures;
        out.kv_disk_restores              = in.kv_disk_restores;
        out.kv_disk_evictions             = in.kv_disk_evictions;
        out.kv_disk_drops                 = in.kv_disk_drops;
        out.kv_disk_drop_reasons          = in.kv_disk_drop_reasons;
        out.kv_disk_save_seconds          = in.kv_disk_save_seconds;
        out.kv_disk_load_seconds          = in.kv_disk_load_seconds;
        out.kv_disk_capacity_bytes        = in.kv_disk_capacity_bytes;
        out.kv_disk_used_bytes            = in.kv_disk_used_bytes;
        out.kv_disk_entry_count           = in.kv_disk_entry_count;
        out.kv_disk_spill_active          = in.kv_disk_spill_active;
        out.kv_disk_defrag_active         = in.kv_disk_defrag_active;
        out.kv_disk_storage_bytes         = in.kv_disk_storage_bytes;
        out.kv_disk_restore_active        = in.kv_disk_restore_active;
        out.kv_disk_pending_jobs          = in.kv_disk_pending_jobs;
        out.kv_disk_spill_elapsed_seconds = in.kv_disk_spill_elapsed_seconds;
    }

    // Keeps the newest disk snapshot seen from either the scheduler's blocking read or an
    // observer's non-blocking one, so disk counters never step backwards between reads.
    void note_kv_disk_snapshot_locked(const auto& disk) const noexcept {
        if (disk.sequence <= latest_disk_sequence_) { return; }
        latest_disk_sequence_ = disk.sequence;
        assign_kv_disk_stats(latest_disk_stats_, disk);
    }

    void publish_runtime_stats() {
        RuntimeStats snapshot = cumulative_stats_;
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
            published_waiting_requests_.store(snapshot.waiting_requests, std::memory_order_relaxed);
        }
        snapshot.prefilling_requests =
            (prefill_lane_.has_value() ? 1U : 0U) + (suspended_prefill_lane_.has_value() ? 1U : 0U);
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            ++snapshot.running_requests;
            if (slots_[lane]->decode_ready && !slots_[lane]->growth_blocked) {
                ++snapshot.decode_ready_requests;
            }
            if (slots_[lane]->growth_blocked) { ++snapshot.kv_growth_blocked_requests; }
        }
        snapshot.kv_suspended_requests      = static_cast<std::uint32_t>(suspended_.size());
        snapshot.kv_execution_window_tokens = chunked_execution_ ? 8192U : 0U;
        assign_kv_ram_stats(snapshot, instance_.program->kv_ram_snapshot());
        // The disk tier's mutex can be held by its worker for file I/O; a
        // decode-loop stats publication keeps the last snapshot instead of waiting.
        const auto disk                     = instance_.program->try_kv_disk_snapshot();
        const auto gpu                      = instance_.program->kv_gpu_snapshot();
        snapshot.gpu_kv_main_capacity_pages = gpu.main.page_group_count;
        snapshot.gpu_kv_main_entitled_pages = gpu.main.entitled_pages;
        snapshot.gpu_kv_main_mapped_pages   = gpu.main.mapped_pages;
        snapshot.gpu_kv_main_free_pages     = gpu.main.free_pages;
        snapshot.gpu_kv_spec_capacity_pages = gpu.spec.page_group_count;
        snapshot.gpu_kv_spec_entitled_pages = gpu.spec.entitled_pages;
        snapshot.gpu_kv_spec_mapped_pages   = gpu.spec.mapped_pages;
        snapshot.gpu_kv_spec_free_pages     = gpu.spec.free_pages;
        std::lock_guard lock(stats_mutex_);
        if (disk) { note_kv_disk_snapshot_locked(*disk); }
        copy_kv_disk_stats(snapshot, latest_disk_stats_);
        published_stats_ = snapshot;
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            ConcurrentExecutor* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        std::vector<OutputDelta> events;
        std::vector<RecoveryEvent> recovery_events;
        for (;;) {
            events.clear();
            recovery_events.clear();
            bool withheld = false;
            bool done     = false;
            {
                std::unique_lock lock(request->mutex);
                const auto ready = [&] {
                    return request->done || request->output_withheld || !request->events.empty() ||
                           !request->recovery_events.empty();
                };
                if (cancellation.armed()) {
                    request->cv.wait_for(lock, std::chrono::milliseconds(10), ready);
                } else {
                    request->cv.wait(lock, ready);
                }
                events.swap(request->events);
                recovery_events.swap(request->recovery_events);
                withheld = std::exchange(request->output_withheld, false);
                done     = request->done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    for (const auto& event : recovery_events) { sink->recovery_event(event); }
                    for (OutputDelta& event : events) { sink->publish(std::move(event)); }
                    if (withheld && !done) { sink->output_withheld(); }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    signal_control();
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        signal_control();
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    signal_control();
                }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    struct Request {
        Request(std::uint64_t request_identity, PreparedPrompt input, OutputSession output_session,
                PromptSummary summary, double frontend_seconds,
                ResolvedRequestOptions request_options, OutputDelivery output_delivery,
                Clock::time_point limit, Clock::time_point submit_time, HostInputLease input_lease,
                bool generation_recovery)
            : id(request_identity), host_input(std::move(input_lease)), prompt(std::move(input)),
              output(std::move(output_session)), prompt_summary(summary),
              resident_prompt_tokens(summary.prompt_tokens), prepare_seconds(frontend_seconds),
              options(std::move(request_options)), delivery(output_delivery), deadline(limit),
              submitted(submit_time), pending_since(submit_time),
              stop_suppression_active(!output.model_stop_tokens_allowed()) {
            if (generation_recovery && !options.output.raw) {
                if constexpr (kGenerationRecovery) {
                    recovery_context = output.generation_recovery_context();
                }
                guard_repeated_reasoning = recovery_context != nullptr;
                guard_repeated_content   = true;
                guard_short_loops        = kShortLoopCuts;
            }
        }

        const std::uint64_t id;
        std::uint64_t queue_order = 0;
        HostInputLease host_input;
        PreparedPrompt prompt;
        OutputSession output;
        PromptSummary prompt_summary;
        // Length of the prompt prefix the next recovery splice copies. The admitted
        // prompt_summary.prompt_tokens value stays unchanged for usage reporting.
        std::uint32_t resident_prompt_tokens = 0;
        double prepare_seconds               = 0.0;
        ResolvedRequestOptions options;
        OutputDelivery delivery = OutputDelivery::TerminalOnly;
        Clock::time_point deadline;
        bool cache_fallback = false;
        // GenerationResult::longest_kept_prefix_tokens, measured at the first admission attempt.
        std::optional<std::uint32_t> longest_kept_prefix;
        Clock::time_point submitted;
        double queued_seconds    = 0;
        double copy_hold_seconds = 0;
        std::optional<Clock::time_point> copy_hold_started;
        Clock::time_point pending_since;
        std::optional<Clock::time_point> first_token;
        std::optional<GenerationBudget> budget;
        std::optional<BeginSummary> begin;
        std::vector<TokenId> generated;
        std::string content;
        std::string reasoning;
        std::vector<TokenLogprob> content_logprobs;
        std::vector<TokenLogprob> reasoning_logprobs;
        std::vector<ReasoningLimitForcedToken> forced_reasoning_tokens;
        std::optional<std::uint32_t> lane;
        std::atomic<bool> cancelled{false};
        std::array<bool, kMaximumConcurrency> preservation_unavailable{};
        std::array<std::uint64_t, kMaximumConcurrency> preservation_ram_versions{};
        std::array<std::uint64_t, kMaximumConcurrency> preservation_lane_versions{};
        bool decode_ready            = false;
        bool stop_suppression_active = false;
        std::shared_ptr<const RecoveryContext> recovery_context;
        GenerationRecoveryStats recovery;
        std::uint32_t cycle_exclusions         = 0;
        std::uint32_t attempt_cycle_exclusions = 0;
        std::array<std::size_t, 3> exclusion_positions{};
        ToolCycleMask nudged_tool_proofs;
        std::uint32_t capped_nudge_period = 0;
        ToolCycleMask tool_history_edits;
        bool tool_escalation   = false;
        bool edited_tool_retry = false;
        // The request still occupies the retained source while reclaim may be reading its KV.
        bool recovery_source_retained = false;

        struct RetryAncestor {
            std::uint32_t lane;
            std::uint64_t version;
        };

        // A disposable retry must not fund itself by evicting the writable image it forked.
        std::optional<RetryAncestor> retry_ancestor;
        std::string recovery_cause;
        std::vector<ToolGrammarDiagnostic> tool_diagnostics;
        bool tool_turn_truncated = false;
        ToolCycleDecision recovery_tool_cycle;
        std::optional<ResolvedSamplingParameters> recovery_sampling;
        bool recovery_pending          = false;
        bool retry_before_forced_close = false;
        // Retry strategy only. Corroborated replay evidence belongs to OutputSession.
        bool nonthinking_recovery     = false;
        bool reasoning_limit_recovery = false;
        PublishedOutput withheld_replacement;
        std::uint32_t withheld_content_tokens = 0;
        std::size_t recovery_reasoning_begin  = 0;
        std::vector<ChatMessage> prior_recovery_feedback;
        RepeatedChannelSpan<> reasoning_cycle;
        RepeatedChannelSpan<> content_cycle;
        std::unique_ptr<RepeatedChannelSpan<RepeatedAnswerSpan>> tool_content_cycle;
        ShortLoopGuard short_loops;
        // The loop a queued continuation cuts. Until the continuation is funded, the lane keeps
        // its whole attempt and can resume decoding it.
        std::optional<ShortLoop> loop_cut;
        // Settled reasoning not yet published because it repeats
        // (ShortLoopGuard::holds_reasoning). Every publication and terminal path releases it first.
        PublishedOutput held_reasoning;
        // The attempt token at which the held text begins.
        std::optional<std::size_t> hold_begin;
        // Published output after a hidden content close, kept until the output session releases or
        // drops it, and the one-based position of that close in the attempt.
        PublishedOutput withheld_after_close;
        std::optional<std::size_t> hidden_close_position;
        // The attempt's tokens: the ones a cut moved into the resident prompt, then `generated`
        // from segment_begin on.
        std::vector<TokenId> continued_tokens;
        std::size_t segment_begin = 0;
        bool guard_short_loops    = false;
        // What the current replacement or continuation prefill answers, for its events.
        std::string replacement_cause;
        bool forced_tool_attempt                = false;
        bool guard_repeated_reasoning           = false;
        bool guard_repeated_content             = false;
        std::uint32_t previous_reasoning_tokens = 0;
        std::size_t attempt_begin               = 0;
        std::uint32_t original_output_tokens    = 0;
        std::uint32_t retained_output_tokens    = 0;
        std::uint32_t attempt_published_tokens  = 0;
        // A token may contribute to several content deltas or to both text and scores.
        std::vector<std::uint8_t> attempt_publication;
        GenerationTimings initial_timings;
        double previous_decode_seconds = 0.0;
        SpeculativeStats previous_speculative;

        std::optional<BasePlan> base_plan;
        std::array<std::optional<Plan>, kMaximumConcurrency> lane_plans{};
        std::array<std::uint64_t, kMaximumConcurrency> lane_plan_versions{};
        std::optional<Plan> ram_plan;
        std::uint64_t ram_index_version = 0;
        std::optional<Plan> disk_plan;
        std::uint64_t disk_index_version = 0;
        AdmissionResources admission_resources;
        AdmissionResources completion_resources;
        bool completion_member             = false;
        std::uint32_t window_output_tokens = 0;
        std::uint32_t window_budget_origin = 0;
        std::size_t suspension_bytes       = 0;
        bool growth_blocked                = false;
        // The window grant or recovery retry waits for retained lanes' RAM captures to land, or
        // for a parked admission to release the victims it holds; KV-pressure planning does
        // not take this request as its recipient meanwhile.
        bool retained_reclaim_pending   = false;
        bool recovery_waiting_resources = false;
        ExecutionWindow recovery_window;
        std::optional<AdmissionResources> pending_recovery_claim;
        std::uint32_t suspension_count  = 0;
        std::uint32_t resumed_at_output = 0;
        GenerationTimings suspended_timings;
        SpeculativeStats suspended_speculative;
        std::uint32_t suspended_captured_checkpoint = 0;
        std::uint32_t suspended_restored_checkpoint = 0;
        std::uint64_t remaining_service_work        = 0;
        std::uint64_t backfill_epoch                = 0;
        BackfillClass backfill_class                = BackfillClass::None;
        double kv_ram_save_seconds                  = 0;
        double kv_ram_load_seconds                  = 0;
        double kv_disk_save_seconds                 = 0;
        double kv_disk_load_seconds                 = 0;
        double kv_disk_h2d_seconds                  = 0;

        std::mutex mutex;
        std::condition_variable cv;
        std::vector<OutputDelta> events;
        std::vector<RecoveryEvent> recovery_events;
        // Text was withheld since the consumer last woke (OutputSink::output_withheld).
        bool output_withheld = false;
        GenerationResult result;
        std::exception_ptr error;
        bool done              = false;
        bool consumer_released = false;
        bool capacity_released = false;
    };

    struct RoundMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<RoundBudget, kMaximumConcurrency> budgets{};
        std::size_t size = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const RoundBudget> budget_span() const noexcept {
            return {budgets.data(), size};
        }
    };

    struct ActiveAdmissionSet {
        std::array<ActiveAdmissionSnapshot, kMaximumConcurrency> requests{};
        std::size_t size = 0;

        [[nodiscard]] std::span<const ActiveAdmissionSnapshot> span() const noexcept {
            return {requests.data(), size};
        }
    };

    enum class AdmissionProgress : std::uint8_t {
        None,
        ControlProgress,
        CopyHold,
        RanGpuUnit,
    };

    struct LaneChoice {
        std::uint32_t lane          = 0;
        bool evict_retained         = false;
        std::uint64_t ram_entry_id  = 0;
        std::uint64_t disk_entry_id = 0;
        std::optional<std::uint32_t> fork_source;
        bool preserve_source = false;
        std::array<std::uint8_t, kMaximumConcurrency> protected_lanes{};
    };

    struct CopyHold {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
        Plan plan;
        std::optional<std::uint32_t> fork_source;
        std::uint64_t fork_source_version = 0;
        bool ram_hit                      = false;
        std::uint64_t ram_entry_id        = 0;
        bool ram_claimed                  = false;
        bool ram_consumed                 = false;
        CacheReadIntent ram_read_intent   = CacheReadIntent::Consume;
        bool disk_hit                     = false;
        std::uint64_t disk_entry_id       = 0;
        bool disk_claimed                 = false;
        bool disk_consumed                = false;
        std::uint64_t disk_restore_epoch  = 0;
        std::array<std::uint32_t, kMaximumConcurrency> victim_lanes{};
        std::size_t victim_count = 0;
        bool victims_evicted     = false;
        bool restored            = false;
        bool needs_prefill       = false;
        // start_prefill_lane was entered; the lane's resident state may have changed.
        bool prefill_attempted = false;
        // Set for a generation-recovery retry: its lane and output stay with the retry,
        // so a failed host restore replans or cold-prefills this lane from the base plan.
        std::optional<BasePlan> recovery_base;
        std::uint8_t recovery_stale_retries = 0;
        // Cancelled while other lanes decode: restore work has stopped and the copies already
        // queued are fenced; the hold drains once they settle.
        bool cancel_pending = false;
        // The host restore failed. While other lanes decode, its copies are fenced the same
        // way; cleanup discards only sources classified invalid.
        bool restore_failed        = false;
        bool discard_failed_source = true;
        bool replan_restore        = false;
    };

    [[nodiscard]] static bool membership_contains(const RoundMembership& membership,
                                                  std::uint32_t lane) noexcept {
        for (std::size_t i = 0; i < membership.size; ++i) {
            if (membership.lanes[i] == lane) { return true; }
        }
        return false;
    }

    // The records of one committed round, split by the channel their tokens publish to.
    struct ChannelLogprobs {
        std::vector<PositionedLogprob> content;
        std::vector<PositionedLogprob> reasoning;
        std::optional<ReasoningLimitForcedToken> forced_reasoning_token;
    };

    // Builds the records of the tokens the pending preview accepted. `tokens` is the accepted
    // prefix and `first_slot` its first slot in the round's logprob storage. Must run between
    // preview() and commit_preview(), while the session still reports the token channels.
    [[nodiscard]] static ChannelLogprobs collect_token_logprobs(const Request& request,
                                                                const RoundLogprobs& logprobs,
                                                                std::size_t first_slot,
                                                                std::span<const TokenId> tokens) {
        ChannelLogprobs records;
        if (tokens.empty()) { return records; }
        const auto forced = request.output.reasoning_limit_forced_close_token();
        if (forced && tokens.front() == *forced) {
            records.forced_reasoning_token =
                ReasoningLimitForcedToken{.generated_token_index = static_cast<std::uint32_t>(
                                              request.generated.size() - tokens.size()),
                                          .token          = *forced,
                                          .target_logprob = std::nullopt};
            if (request.options.output.top_logprobs) {
                records.forced_reasoning_token->target_logprob =
                    logprobs.record(first_slot, *forced, 0).logprob;
            }
        }
        if (!request.options.output.top_logprobs) { return records; }
        if (logprobs.empty()) {
            throw std::logic_error("target round carries no token logprobs for a request row");
        }
        const auto channels = request.output.preview_token_channels();
        if (channels.size() != tokens.size()) {
            throw std::logic_error("output preview does not cover the accepted tokens");
        }
        const std::uint32_t top_count = *request.options.output.top_logprobs;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::optional<OutputChannel> channel = channels[i];
            if (!channel || (*channel == OutputChannel::Reasoning &&
                             request.options.output.logprob_channels == LogprobChannels::Content)) {
                continue;
            }
            auto& channel_records =
                *channel == OutputChannel::Reasoning ? records.reasoning : records.content;
            const auto position =
                request.generated.size() - request.attempt_begin - tokens.size() + i + 1;
            channel_records.push_back({logprobs.record(first_slot + i, tokens[i], top_count),
                                       static_cast<std::uint32_t>(position)});
        }
        return records;
    }

    static void commit_reasoning_limit_provenance(const std::shared_ptr<Request>& request,
                                                  const ChannelLogprobs& records) {
        // Caller-stop handling may have licensed the close without forcing it.
        // Retain provenance only when the committed frontend confirms intervention.
        if (records.forced_reasoning_token &&
            request->output.reasoning_limit_stats().forced_closes >
                request->forced_reasoning_tokens.size()) {
            request->forced_reasoning_tokens.push_back(*records.forced_reasoning_token);
        }
    }

    // Moves each channel's records onto that channel's delta. A channel whose tokens published no
    // text this round (text held for a stop-string or UTF-8 boundary) gets a textless delta.
    static void attach_token_logprobs(PublishedOutput& output, ChannelLogprobs records) {
        const auto attach = [&output](OutputChannel channel,
                                      std::vector<PositionedLogprob>& tokens) {
            if (tokens.empty()) { return; }
            const auto add = [&](PublishedDelta& delta) {
                delta.logprobs.reserve(tokens.size());
                for (const auto& token : tokens) { delta.logprobs.push_back(token.value); }
                if (channel == OutputChannel::Content) {
                    delta.scored_positions.reserve(tokens.size());
                    for (const auto& token : tokens) {
                        delta.scored_positions.push_back(token.position);
                    }
                }
            };
            for (auto& delta : output) {
                if (delta.channel == channel) {
                    add(delta);
                    return;
                }
            }
            PublishedDelta delta(OutputDelta{.channel = channel, .text = {}});
            add(delta);
            output.push_back(std::move(delta));
        };
        attach(OutputChannel::Reasoning, records.reasoning);
        attach(OutputChannel::Content, records.content);
    }

    [[nodiscard]] PublishedOutput commit_output_preview(const std::shared_ptr<Request>& request,
                                                        ChannelLogprobs records = {}) {
        if constexpr (requires { request->output.settle_reasoning_logprobs(records.reasoning); }) {
            if (request->options.output.top_logprobs &&
                request->options.output.logprob_channels == LogprobChannels::ContentAndReasoning) {
                request->output.settle_reasoning_logprobs(records.reasoning);
            }
        }
        auto published = request->output.commit_preview();
        commit_reasoning_limit_provenance(request, records);
        attach_token_logprobs(published, std::move(records));
        if constexpr (kHiddenContentCloses) {
            published = settle_content_close(request, std::move(published));
        }
        return release_held_reasoning(*request, std::move(published));
    }

    void publish_hidden_close(const std::shared_ptr<Request>& request, RecoveryEventKind kind,
                              std::string_view cause) {
        const std::size_t position = request->hidden_close_position.value();
        auto event                 = make_recovery_event(*request, kind, cause);
        event.hidden_close         = HiddenCloseEvidence{
            .position = position, .following_tokens = attempt_tokens(*request) - position};
        if (kind != RecoveryEventKind::CloseHidden) { request->hidden_close_position.reset(); }
        {
            std::lock_guard lock(request->mutex);
            request->recovery_events.push_back(std::move(event));
        }
        request->cv.notify_one();
    }

    // Applies what the committed round did to a content close. Withheld output keeps its token
    // scores and origins, so a release publishes and charges it like any other text, and a drop
    // leaves no trace of it outside the generated tokens.
    [[nodiscard]] PublishedOutput settle_content_close(const std::shared_ptr<Request>& request,
                                                       PublishedOutput published) {
        if (const auto update = request->output.take_content_close_update()) {
            switch (update->action) {
            case ContentCloseAction::Hidden:
                // The round ends at the close, so its output precedes it.
                request->hidden_close_position = attempt_tokens(*request);
                ++request->recovery.content_closes_hidden;
                publish_hidden_close(request, RecoveryEventKind::CloseHidden, "content_close");
                return published;
            case ContentCloseAction::Released: {
                PublishedOutput output = std::exchange(request->withheld_after_close, {});
                for (auto& delta : published) { output.push_back(std::move(delta)); }
                ++request->recovery.content_closes_released;
                publish_hidden_close(request, RecoveryEventKind::CloseReleased, "tool_calls");
                return output;
            }
            case ContentCloseAction::Dropped:
                request->withheld_after_close.clear();
                publish_hidden_close(request, RecoveryEventKind::CloseDropped, update->cause);
                return published;
            }
        }
        if (!request->output.withholds_content()) { return published; }
        for (auto& delta : published) { request->withheld_after_close.push_back(std::move(delta)); }
        if (request->delivery == OutputDelivery::Streaming) {
            {
                std::lock_guard lock(request->mutex);
                request->output_withheld = true;
            }
            request->cv.notify_one();
        }
        return {};
    }

    [[nodiscard]] static PublishedOutput release_held_reasoning(Request& request,
                                                                PublishedOutput published = {}) {
        if (request.held_reasoning.empty()) { return published; }
        PublishedOutput output = std::exchange(request.held_reasoning, {});
        for (auto& delta : published) { output.push_back(std::move(delta)); }
        return output;
    }

    static void configure_publication_accounting(const Request& request, OutputSession& output) {
        if constexpr (kGenerationRecovery) {
            if (request.recovery_context && request.delivery == OutputDelivery::Streaming) {
                output.enable_publication_accounting();
            }
        }
    }

    [[nodiscard]] static bool has_streamed_prose(const Request& request) noexcept {
        return request.delivery == OutputDelivery::Streaming && !request.content.empty();
    }

    static void count_retained_delta(Request& request, const PublishedDelta& delta) {
        if (!request.recovery_context || delta.channel != OutputChannel::Content) { return; }
        const auto record = [&](std::uint32_t position) {
            if (position == 0 || position > request.generated.size() - request.attempt_begin) {
                throw std::logic_error("output attribution escaped the committed attempt");
            }
            if (request.attempt_publication.size() < position) {
                request.attempt_publication.resize(position);
            }
            if (std::exchange(request.attempt_publication[position - 1], 1) == 0) {
                ++request.attempt_published_tokens;
            }
        };
        for (const auto& origin : delta.origins) { record(origin.position); }
        for (const auto position : delta.scored_positions) { record(position); }
    }

    [[nodiscard]] static std::uint32_t retry_output_tokens(const Request& request) noexcept {
        return request.original_output_tokens - request.retained_output_tokens -
               request.attempt_published_tokens;
    }

    static void replace_attempt_budget(Request& request, const RequestPlanSummary& plan) {
        request.recovery.discarded_output_tokens +=
            request.generated.size() - request.attempt_begin - request.attempt_published_tokens;
        request.attempt_begin = request.generated.size();
        request.retained_output_tokens += std::exchange(request.attempt_published_tokens, 0);
        request.attempt_publication.clear();
        // The streaming transcript cannot be retracted, but reasoning in it is not charged
        // to the replacement. A terminal-only caller sees only the surviving attempt.
        if (request.delivery == OutputDelivery::TerminalOnly) {
            request.content.clear();
            request.content_logprobs.clear();
            request.reasoning.clear();
            request.reasoning_logprobs.clear();
        }
        request.budget.emplace(plan.effective_output_tokens, plan.effective_limit_reason);
    }

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       bool notify = true, bool release_replacement = false) {
        request->hold_begin.reset();
        if (request->nonthinking_recovery && request->recovery.attempts != 0 &&
            !release_replacement) {
            PublishedOutput visible;
            for (auto& delta : output) {
                if (delta.channel == OutputChannel::Content) {
                    request->withheld_replacement.push_back(std::move(delta));
                } else {
                    visible.push_back(std::move(delta));
                }
            }
            output = std::move(visible);
        }
        for (const auto& delta : output) {
            const bool reasoning = delta.channel == OutputChannel::Reasoning;
            std::string& full    = reasoning ? request->reasoning : request->content;
            full += delta.text;
            auto& logprobs = reasoning ? request->reasoning_logprobs : request->content_logprobs;
            logprobs.insert(logprobs.end(), delta.logprobs.begin(), delta.logprobs.end());
        }
        if (request->delivery != OutputDelivery::Streaming || output.empty()) { return; }
        {
            std::lock_guard lock(request->mutex);
            for (auto& delta : output) {
                count_retained_delta(*request, delta);
                request->events.push_back(std::move(delta));
            }
        }
        if (notify) { request->cv.notify_one(); }
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(const std::shared_ptr<Request>& request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        signal_control();
        release_consumer(request);
    }

    void signal_control(bool all = false) noexcept {
        control_dirty_.store(true, std::memory_order_release);
        if (all) {
            queue_cv_.notify_all();
        } else {
            queue_cv_.notify_one();
        }
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        request->base_plan.reset();
        for (auto& plan : request->lane_plans) { plan.reset(); }
        request->ram_plan.reset();
        request->ram_index_version = 0;
        request->disk_plan.reset();
        request->disk_index_version = 0;
    }

    void retire_request(const std::shared_ptr<Request>& request) {
        if (chunked_execution_) {
            instance_.program->discard_suspended(request->id);
            instance_.program->release_suspension_credit(request->id);
            std::erase(suspended_, request);
            std::erase(pressure_victims_, request);
            std::erase(recovery_queue_, request);
            if (growth_priority_ == request->id) growth_priority_ = 0;
            request->decode_ready               = false;
            request->recovery_pending           = false;
            request->recovery_waiting_resources = false;
            release_completion_claim(request);
        }
        if (request->lane) {
            const std::uint32_t lane = *request->lane;
            if (suspended_prefill_lane_ == lane) { suspended_prefill_lane_.reset(); }
            if (slots_[lane] == request) { remove_completed_slot(lane); }
        }
        publish_runtime_stats();
    }

    // The request is taken by value: callers may pass slots_[lane] itself, which
    // retire_request() resets before the result is published through the request.
    // NOLINTNEXTLINE(performance-unnecessary-value-param): the copy keeps the request alive.
    void complete_error(std::shared_ptr<Request> request, std::exception_ptr error) {
        end_copy_hold(request);
        try {
            retire_request(request);
        } catch (...) {
            // Removed ingress requests are no longer discoverable by fail_all().
            refuse_requests();
            publish_error_result(request, error);
            throw;
        }
        publish_error_result(request, std::move(error));
    }

    void publish_error_result(const std::shared_ptr<Request>& request,
                              std::exception_ptr error) noexcept {
        if (request_done(*request)) { return; }
        discard_replacement(request);
        request->recovery.cycle_exclusions = request->cycle_exclusions;
        if (request->hidden_close_position) {
            detail::run_secondary_cleanup([&] {
                publish_hidden_close(request, RecoveryEventKind::CloseDropped,
                                     is_request_local_error(error) ? "request_error"
                                                                   : "engine_error");
            });
        }
        detail::run_secondary_cleanup(
            [&] { flush_tool_diagnostics(request, ToolRetryDisposition::Exhausted); });
        // Explicit recovery exhaustion already published its terminal event.
        if (has_recovery_activity(*request) &&
            request->recovery.outcome != RecoveryOutcome::Exhausted) {
            detail::run_secondary_cleanup([&] {
                publish_recovery(request, RecoveryEventKind::Finished,
                                 is_request_local_error(error) ? "request_error" : "engine_error");
            });
        }
        error = detail::published_engine_failure(error);
        detail::run_secondary_cleanup([&] {
            auto reasoning_limit          = request->output.reasoning_limit_stats();
            reasoning_limit.forced_tokens = request->forced_reasoning_tokens;
            error = attach_request_stats(error, request->recovery, std::move(reasoning_limit));
        });
        release_planning_state(request);
        request->prompt = {};
        request->host_input.reset();
        {
            std::lock_guard lock(request->mutex);
            if (request->done) { return; }
            log_request_completion(*request, request->generated.size(), std::nullopt);
            request->error = std::move(error);
            request->done  = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    void log_request_completion(const Request& request, std::size_t output_tokens,
                                std::optional<FinishReason> reason) noexcept {
        if constexpr (requires {
                          instance_.program->log_request_completion(
                              request.id, request.prompt_summary.prompt_tokens, output_tokens,
                              request.options.execution.sampling, reason);
                      }) {
            instance_.program->log_request_completion(
                request.id, request.prompt_summary.prompt_tokens, output_tokens,
                request.options.execution.sampling, reason);
        }
    }

    static void discard_replacement(const std::shared_ptr<Request>& request) {
        request->recovery.discarded_content_tokens += request->withheld_content_tokens;
        request->withheld_content_tokens = 0;
        request->withheld_replacement.clear();
    }

    [[nodiscard]] static bool has_recovery_activity(const Request& request) noexcept {
        return request.cycle_exclusions != 0 || !request.recovery_cause.empty() ||
               request.recovery.forced_tool_call || request.recovery.loop_cuts() != 0;
    }

    // Whether the lane runs a retry or a continuation rather than the admitted prompt.
    [[nodiscard]] static bool replaced_prompt(const Request& request) noexcept {
        return request.recovery.attempts != 0 || request.recovery.loop_cuts() != 0;
    }

    [[nodiscard]] static RecoveryEvent
    make_recovery_event(const Request& request, RecoveryEventKind kind, std::string_view cause) {
        RecoveryEvent event{.kind                     = kind,
                            .attempt_cycle_exclusions = request.attempt_cycle_exclusions,
                            .exclusion_positions      = request.exclusion_positions,
                            .cause                    = std::string(cause),
                            .attempts                 = request.recovery.attempts,
                            .cycle_exclusions         = request.cycle_exclusions,
                            .discarded_tool_calls     = request.recovery.discarded_tool_calls,
                            .discarded_reasoning_tokens =
                                request.recovery.discarded_reasoning_tokens,
                            .discarded_output_tokens  = request.recovery.discarded_output_tokens,
                            .framing_repairs          = request.recovery.framing_repairs,
                            .discarded_content_tokens = request.recovery.discarded_content_tokens,
                            .generated_tokens         = request.generated.size(),
                            .remaining_tokens = request.budget ? request.budget->remaining() : 0};
        if (kind == RecoveryEventKind::RetryStarted) {
            event.sampling        = request.recovery_sampling;
            event.enable_thinking = request.output.in_reasoning();
        }
        return event;
    }

    void publish_recovery(const std::shared_ptr<Request>& request, RecoveryEventKind kind,
                          std::string_view cause) {
        auto event = make_recovery_event(*request, kind, cause);
        {
            std::lock_guard lock(request->mutex);
            request->recovery_events.push_back(std::move(event));
        }
        request->cv.notify_one();
    }

    // Delay only failed-attempt diagnostics until the retry outcome is known. The ordinary
    // recovery events continue to report scheduling progress while the request is live.
    void flush_tool_diagnostics(const std::shared_ptr<Request>& request,
                                ToolRetryDisposition disposition) {
        if constexpr (requires { request->output.take_tool_grammar_diagnostic(); }) {
            if (request->tool_diagnostics.empty()) { return; }
            std::lock_guard lock(request->mutex);
            for (auto& diagnostic : request->tool_diagnostics) {
                if (diagnostic.outcome == "retried") { diagnostic.retry_disposition = disposition; }
                auto event = make_recovery_event(*request, RecoveryEventKind::ToolGrammar, {});
                event.tool_grammar.emplace(std::move(diagnostic));
                request->recovery_events.push_back(std::move(event));
            }
            request->tool_diagnostics.clear();
        }
    }

    // The request is taken by value for the same slot-aliasing reason as complete_error().
    // NOLINTNEXTLINE(performance-unnecessary-value-param): the copy keeps the request alive.
    void complete_success(std::shared_ptr<Request> request, FinishReason reason,
                          StopTokenKind stop_token_kind = StopTokenKind::Other) {
        auto replacement = std::move(request->withheld_replacement);
        request->withheld_replacement.clear();
        request->withheld_content_tokens = 0;
        append_output(request, std::move(replacement), false, true);
        release_planning_state(request);
        request->prompt = {};
        request->host_input.reset();
        GenerationResult result;
        result.prompt             = request->prompt_summary;
        result.content            = std::move(request->content);
        result.reasoning          = std::move(request->reasoning);
        result.content_logprobs   = std::move(request->content_logprobs);
        result.reasoning_logprobs = std::move(request->reasoning_logprobs);
        const auto calls          = request->output.tool_calls();
        if (reason != FinishReason::Cancelled) {
            result.tool_calls.assign(calls.begin(), calls.end());
        }
        // A turn that stopped without a tool call is not continued from its frontier.
        if (request->lane && calls.empty() &&
            (reason == FinishReason::StopToken || reason == FinishReason::StopString)) {
            instance_.program->mark_turn_closed(*request->lane);
        }
        result.reasoning_limit               = request->output.reasoning_limit_stats();
        result.reasoning_limit.forced_tokens = request->forced_reasoning_tokens;
        result.recovery                      = request->recovery;
        result.recovery.cycle_exclusions     = request->cycle_exclusions;
        if (!request->output.has_token_grammar()) {
            result.undeclared_tool_call_names =
                Frontend::unconstrained_tool_call_names(result.content, 128);
        }
        for (std::size_t index = 0; index < result.tool_calls.size(); ++index) {
            result.tool_calls[index].id =
                "call_" + std::to_string(request->id) + "_" + std::to_string(index);
        }
        result.reasoning_tokens =
            request->previous_reasoning_tokens + request->output.reasoning_tokens();
        result.finish_reason              = reason;
        result.stop_token_kind            = stop_token_kind;
        result.timings.prepare_seconds    = request->prepare_seconds;
        result.longest_kept_prefix_tokens = request->longest_kept_prefix;
        if (request->begin) {
            result.reused_prompt_tokens           = request->begin->reused_prompt_tokens;
            result.system_prompt_cache_hit_tokens = request->begin->system_prompt_cache_hit_tokens;
            result.prefix_reuse_path              = request->begin->prefix_reuse_path;
            result.prefix_reuse_source            = request->begin->prefix_reuse_source;
        }
        if (request->lane) {
            result.captured_context_checkpoint_tokens =
                instance_.program->captured_context_checkpoint_tokens_lane(*request->lane);
            result.restored_context_checkpoint_tokens =
                instance_.program->restored_context_checkpoint_tokens_lane(*request->lane);
        } else {
            result.captured_context_checkpoint_tokens = request->suspended_captured_checkpoint;
            result.restored_context_checkpoint_tokens = request->suspended_restored_checkpoint;
        }
        result.kv_ram_save_seconds  = request->kv_ram_save_seconds;
        result.kv_ram_load_seconds  = request->kv_ram_load_seconds;
        result.kv_disk_save_seconds = request->kv_disk_save_seconds;
        result.kv_disk_load_seconds = request->kv_disk_load_seconds;
        result.kv_disk_h2d_seconds  = request->kv_disk_h2d_seconds;
        if (request->lane) {
            result.timings = instance_.program->generation_timings_lane(*request->lane);
            result.timings.prepare_seconds = request->prepare_seconds;
            result.speculative = instance_.program->speculative_stats_lane(*request->lane);
        } else {
            result.timings                 = request->suspended_timings;
            result.timings.prepare_seconds = request->prepare_seconds;
            result.speculative             = request->suspended_speculative;
        }
        if (replaced_prompt(*request)) {
            result.timings.prefill_seconds       = request->initial_timings.prefill_seconds;
            result.timings.prefill_phases        = request->initial_timings.prefill_phases;
            result.timings.vision_seconds        = request->initial_timings.vision_seconds;
            result.timings.prefill_tail_tok_s    = request->initial_timings.prefill_tail_tok_s;
            result.timings.prefill_tail_window_s = request->initial_timings.prefill_tail_window_s;
            result.timings.decode_seconds += request->previous_decode_seconds;
            add_speculative(result.speculative, request->previous_speculative);
        }
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        end_copy_hold(request);
        result.timings.queued_seconds    = request->queued_seconds;
        result.timings.copy_hold_seconds = request->copy_hold_seconds;
        const std::string_view recovery_cause =
            reason == FinishReason::Cancelled         ? "cancelled"
            : !calls.empty()                          ? "tool_calls"
            : reason == FinishReason::OutputLimit     ? "output_limit"
            : reason == FinishReason::ContextCapacity ? "context_capacity"
                                                      : "stop";
        try {
            retire_request(request);
            flush_tool_diagnostics(
                request, reason == FinishReason::Cancelled ? ToolRetryDisposition::Cancelled
                         : request->tool_turn_truncated    ? ToolRetryDisposition::Truncated
                                                           : ToolRetryDisposition::Replaced);
            std::lock_guard lock(request->mutex);
            if (request->done) { return; }
            if (has_recovery_activity(*request)) {
                request->recovery_events.push_back(
                    make_recovery_event(*request, RecoveryEventKind::Finished, recovery_cause));
            }
            // Commit the event and result together. Until this point errors can still report
            // the generated tokens from the request.
            static_assert(std::is_nothrow_move_assignable_v<GenerationResult>);
            log_request_completion(*request, request->generated.size(), reason);
            result.generated_token_ids = std::move(request->generated);
            request->result            = std::move(result);
            request->done              = true;
        } catch (...) {
            // Retirement may already have removed the request from the scheduler.
            refuse_requests();
            publish_error_result(request, std::current_exception());
            throw;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        if (!request->output.terminal()) {
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            record_tool_truncation(request);
            auto published = commit_output_preview(request);
            (void)filter_reasoning_replay(request, published, FinishReason::Cancelled);
            append_output(request, std::move(published), false);
        }
        complete_success(request, FinishReason::Cancelled);
    }

    static void set_recovery_outcome(Request& request, RecoveryOutcome outcome,
                                     std::string_view cause, ToolCycleDecision proof = {}) {
        request.recovery.outcome = outcome;
        request.recovery.cause   = cause;
        request.recovery.period  = proof.period;
        request.recovery.count   = proof.count;
    }

    void recovery_exhausted(const std::shared_ptr<Request>& request, const std::string& detail,
                            std::string_view cause = {}) {
        // A failed tool-free attempt is still attributable to the proof that selected it.
        // Otherwise an explicit failure cause supersedes any earlier tool intervention.
        if (request->tool_escalation || cause.empty() || cause == request->recovery_cause) {
            set_recovery_outcome(*request, RecoveryOutcome::Exhausted, request->recovery_cause,
                                 request->recovery_tool_cycle);
        } else {
            set_recovery_outcome(*request, RecoveryOutcome::Exhausted, cause);
        }
        publish_recovery(request, RecoveryEventKind::Exhausted, cause.empty() ? detail : cause);
        const auto lane = *request->lane;
        if (!request->recovery_source_retained) { instance_.program->abort_lane(lane); }
        if (prefill_lane_ && *prefill_lane_ == lane) {
            instance_.request_memory.deactivate();
            prefill_lane_.reset();
        }
        request->recovery_pending = false;
        complete_error(
            request,
            std::make_exception_ptr(RequestError(
                RequestErrorKind::RecoveryExhausted,
                (request->recovery.cause == "tool_schema_invalid"
                     ? "NInfer generated invalid tool arguments; bounded recovery exhausted: "
                 : request->reasoning_limit_recovery
                     ? "NInfer reasoning-limit continuation failed: "
                     : "NInfer detected persistent repeated generation; "
                       "bounded recovery exhausted: ") +
                    detail)));
    }

    static void add_speculative(SpeculativeStats& total, const SpeculativeStats& part) {
        if (!part.enabled) { return; }
        total.backend      = part.backend;
        total.enabled      = true;
        total.draft_window = part.draft_window;
        total.rounds += part.rounds;
        total.drafted_tokens += part.drafted_tokens;
        total.accepted_tokens += part.accepted_tokens;
        total.fallback_steps += part.fallback_steps;
        if (part.p_less_draft_temperature > 0.0F) {
            total.p_less_draft_temperature = part.p_less_draft_temperature;
        }
        auto add = [](auto& into, const auto& values) {
            if (into.size() < values.size()) { into.resize(values.size()); }
            for (std::size_t i = 0; i < values.size(); ++i) { into[i] += values[i]; }
        };
        add(total.accepted_per_position, part.accepted_per_position);
        add(total.rounds_per_draft, part.rounds_per_draft);
    }

    void release_recovery_lane(std::uint32_t lane) noexcept {
        instance_.program->abort_lane(lane);
        if (prefill_lane_ && *prefill_lane_ == lane) {
            instance_.request_memory.deactivate();
            prefill_lane_.reset();
        }
    }

    [[nodiscard]] PrefillStepResult begin_recovery_prefill(const std::shared_ptr<Request>& request,
                                                           std::uint32_t lane, Plan plan) {
        const RequestPlanSummary summary = plan.summary();
        instance_.request_memory.activate(summary.transient_bytes, summary.transient_alignment);
        prefill_lane_                 = lane;
        decode_rounds_since_prefill_  = 0;
        const auto prefill_started    = Clock::now();
        const PrefillStepResult first = instance_.program->start_prefill_lane(
            lane, std::move(request->prompt), std::move(plan), instance_.request_memory.region(),
            prefill_pace(summary.prompt_tokens - summary.reusable_prompt_tokens), &request->output);
        request->recovery.prefill_seconds +=
            std::chrono::duration<double>(Clock::now() - prefill_started).count();
        return first;
    }

    void resolve_recovery_prefill(const std::shared_ptr<Request>& request,
                                  const PrefillStepResult& first) {
        (void)resolve_prefill_step(request, first,
                                   request->cancelled.load(std::memory_order_acquire));
        publish_runtime_stats();
    }

    void recovery_cold_prefill(const std::shared_ptr<Request>& request, std::uint32_t lane,
                               const BasePlan& base) {
        release_recovery_lane(lane);
        const auto first = begin_recovery_prefill(
            request, lane, instance_.program->plan_request_for_lane(lane, request->prompt, base));
        resolve_recovery_prefill(request, first);
    }

    // Claims the host entry and parks the retry in copy-hold, so decode-ready lanes keep
    // running while its RAM or disk prefix restores; admit_complete starts the prefill.
    // Returns false on a disk claim miss, before anything is held.
    [[nodiscard]] bool hold_recovery_restore(const std::shared_ptr<Request>& request,
                                             std::uint32_t lane, bool ram, Plan host_plan,
                                             BasePlan& base, CacheReadIntent read_intent,
                                             std::uint8_t stale_retries = 0) {
        const RequestPlanSummary summary = host_plan.summary();
        if (ram) {
            instance_.program->claim_ram_entry(summary.ram_entry_id);
        } else {
            if (!instance_.program->claim_disk_entry(
                    summary.disk_entry_id, summary.disk_execution_frontier, summary.disk_hash_f_lo,
                    summary.disk_hash_f_hi, summary.reusable_prompt_tokens, summary.disk_reuse_path,
                    summary.disk_committed_generation)) {
                return false;
            }
            try {
                instance_.program->prefetch_disk_plan(summary.disk_entry_id, host_plan);
            } catch (...) {
                detail::run_secondary_cleanup(
                    [&] { instance_.program->release_disk_entry(summary.disk_entry_id); });
                throw;
            }
        }
        copy_hold_.emplace(CopyHold{
            .request                = request,
            .lane                   = lane,
            .plan                   = std::move(host_plan),
            .ram_hit                = ram,
            .ram_entry_id           = ram ? summary.ram_entry_id : 0,
            .ram_claimed            = ram,
            .ram_read_intent        = read_intent,
            .disk_hit               = !ram,
            .disk_entry_id          = ram ? 0 : summary.disk_entry_id,
            .disk_claimed           = !ram,
            .victims_evicted        = true,
            .needs_prefill          = summary.reusable_prompt_tokens < summary.prompt_tokens,
            .recovery_base          = std::move(base),
            .recovery_stale_retries = stale_retries,
        });
        begin_copy_hold(request);
        if (build_round_membership().empty()) { (void)admit_complete(true); }
        return true;
    }

    // Recovery starts only after the generated round is committed. Tool calls
    // remain unpublished; reasoning retries pause an otherwise active lane.
    // Notice-only retries may splice onto the resident prompt.
    [[nodiscard]] static constexpr std::uint32_t maximum_recovery_attempts() noexcept {
        if constexpr (kGenerationRecovery) {
            return RecoveryContext::maximum_attempts;
        } else {
            return 0;
        }
    }

    [[nodiscard]] ToolCycleDecision tool_cycle_action(const Request& request,
                                                      std::span<const ToolCall> calls,
                                                      std::string_view reasoning) const {
        if constexpr (kGenerationRecovery) {
            if (generation_recovery_ && request.recovery_context) {
                return request.recovery_context->tool_cycle_action(
                    calls, reasoning, request.recovery.attempts, request.nudged_tool_proofs,
                    request.capped_nudge_period);
            }
        }
        return {};
    }

    // The prompt and session that resume an attempt whose loop was cut.
    struct LoopContinuation {
        PreparedPrompt prompt;
        OutputSession session;
        std::string reasoning;
        // Kept tokens of the attempt, the appended reasoning close included.
        std::vector<TokenId> kept;
        // Kept tokens the attempt generated itself.
        std::size_t generated_kept  = 0;
        std::uint32_t output_tokens = 0;
        std::optional<TokenId> excluded_token;
    };

    // Cuts that let the reasoning continue. A further loop closes the reasoning instead, so no
    // request can alternate between loops and cuts without end.
    static constexpr std::uint32_t kMaximumReasoningLoopCuts = 3;
    // A lane without a checkpoint in its prompt (a disposable turn) prefills the prompt again. Up
    // to this length that costs less than the loop.
    static constexpr std::uint32_t kMaximumColdContinuationTokens = 16384;

    [[nodiscard]] static std::string_view short_loop_cause(ShortLoopKind kind) noexcept {
        return kind == ShortLoopKind::Reasoning ? "reasoning_loop" : "tool_argument_loop";
    }

    [[nodiscard]] static std::size_t attempt_tokens(const Request& request) noexcept {
        return request.continued_tokens.size() + request.generated.size() - request.segment_begin;
    }

    void publish_short_loop(const std::shared_ptr<Request>& request, RecoveryEventKind kind,
                            std::string_view cause, const ShortLoop& loop, std::size_t kept) {
        auto event = make_recovery_event(*request, kind, cause);
        event.loop = ShortLoopEvidence{.position    = loop.cycle.begin + 1,
                                       .period      = loop.cycle.period,
                                       .repeated    = loop.cycle.repeated,
                                       .kept_tokens = kept};
        {
            std::lock_guard lock(request->mutex);
            request->recovery_events.push_back(std::move(event));
        }
        request->cv.notify_one();
    }

    // Lets a proved loop run on: its text is published and its tail is not reported again.
    void leave_short_loop(const std::shared_ptr<Request>& request) {
        const ShortLoop loop = request->short_loops.found().value();
        append_output(request, release_held_reasoning(*request));
        request->loop_cut.reset();
        request->short_loops.dismiss();
        publish_short_loop(request, RecoveryEventKind::LoopKept, short_loop_cause(loop.kind), loop,
                           attempt_tokens(*request));
    }

    // Queues a continuation for a loop proved in a settled, nonterminal round. A looping tool call
    // is drawn again once: legitimate repetitive data repeats in the second draw and then stands.
    bool cut_short_loop(const std::shared_ptr<Request>& request, PublishedOutput& published,
                        FinishReason reason, std::size_t round_tokens) {
        const auto loop = request->short_loops.found();
        if (!loop || reason != FinishReason::None) { return false; }
        if (loop->kind == ShortLoopKind::ToolArguments) {
            append_output(request, std::exchange(published, {}));
            if (request->recovery.tool_loop_redraws != 0) {
                leave_short_loop(request);
                return false;
            }
        } else {
            if (!request->hold_begin) {
                request->hold_begin = attempt_tokens(*request) - round_tokens;
            }
            request->held_reasoning = std::exchange(published, {});
        }
        request->loop_cut = loop;
        queue_recovery(request);
        return true;
    }

    // Withholds repeating reasoning, so that a later cut removes it before a client sees it.
    [[nodiscard]] static bool hold_repeating_reasoning(Request& request, PublishedOutput& published,
                                                       std::size_t round_tokens) {
        if (!request.short_loops.holds_reasoning() ||
            std::ranges::any_of(published, [](const auto& delta) {
                return delta.channel != OutputChannel::Reasoning;
            })) {
            return false;
        }
        if (!request.hold_begin) { request.hold_begin = attempt_tokens(request) - round_tokens; }
        request.held_reasoning = std::exchange(published, {});
        return true;
    }

    // Rebuilds the attempt from the tokens before the loop; nullopt when it cannot resume there.
    [[nodiscard]] std::optional<LoopContinuation> prepare_loop_continuation(Request& request,
                                                                            std::uint32_t lane) {
        const auto started    = Clock::now();
        const ShortLoop& loop = request.loop_cut.value();
        const bool reasoning  = loop.kind == ShortLoopKind::Reasoning;
        if (!request.options.execution.allow_prefix_reuse ||
            request.options.execution.force_cold_prefill) {
            return std::nullopt;
        }
        std::vector<TokenId> prompt;
        std::uint32_t checkpoint = 0;
        if (!instance_.program->copy_reusable_prompt(lane, request.resident_prompt_tokens, prompt,
                                                     checkpoint) ||
            (checkpoint == 0 && prompt.size() > kMaximumColdContinuationTokens)) {
            return std::nullopt;
        }
        LoopContinuation result;
        result.kept = request.continued_tokens;
        result.kept.insert(result.kept.end(),
                           request.generated.begin() +
                               static_cast<std::ptrdiff_t>(request.segment_begin),
                           request.generated.end());
        const std::uint64_t allowance =
            std::uint64_t{request.budget.value().remaining()} + result.kept.size();
        // Published reasoning stays even where it already repeats.
        result.generated_kept =
            reasoning ? std::max(loop.keep, request.hold_begin.value()) : loop.keep;
        const bool close =
            reasoning && (request.recovery.reasoning_loop_cuts >= kMaximumReasoningLoopCuts ||
                          !request.output.in_reasoning());
        if (reasoning && !close) {
            result.excluded_token = result.kept.at(result.generated_kept - loop.cycle.period);
        }
        result.kept.resize(result.generated_kept);
        auto resumed = instance_.loaded->frontend.continue_generation(
            std::move(prompt), result.kept, request.output, close);
        if (!resumed) { return std::nullopt; }
        const auto continued = resumed->prompt.token_ids().subspan(request.resident_prompt_tokens);
        result.kept.assign(continued.begin(), continued.end());
        result.prompt        = std::move(resumed->prompt);
        result.session       = std::move(resumed->session);
        result.reasoning     = std::move(resumed->reasoning);
        result.output_tokens = static_cast<std::uint32_t>(allowance - result.kept.size());
        request.recovery.prepare_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();
        return result;
    }

    // Replaces the looping attempt by its funded continuation. The discarded tokens are refunded
    // to the output allowance; the kept ones stay charged.
    void commit_loop_cut(const std::shared_ptr<Request>& request, LoopContinuation continuation,
                         PreparedPrompt prompt, OutputSession session,
                         const RequestPlanSummary& plan) {
        const ShortLoop loop        = std::exchange(request->loop_cut, std::nullopt).value();
        const bool reasoning        = loop.kind == ShortLoopKind::Reasoning;
        const std::size_t discarded = attempt_tokens(*request) - continuation.generated_kept;
        const std::uint32_t dropped =
            request->output.reasoning_tokens() - session.reasoning_tokens();
        const bool closed        = continuation.kept.size() != continuation.generated_kept;
        const FinishReason limit = request->budget->limit_reason();
        auto& stats              = request->recovery;
        stats.discarded_output_tokens += discarded;
        stats.discarded_reasoning_tokens += dropped;
        request->previous_reasoning_tokens += dropped;
        ++(!reasoning ? stats.tool_loop_redraws
           : closed   ? stats.reasoning_loop_closes
                      : stats.reasoning_loop_cuts);

        if (reasoning) {
            // The kept part of the withheld text, with its scores when they were requested.
            PublishedDelta delta(OutputDelta{.channel = OutputChannel::Reasoning, .text = {}});
            const auto published = request->reasoning.size() - request->recovery_reasoning_begin;
            delta.text           = continuation.reasoning.substr(published);
            for (auto& held : request->held_reasoning) {
                const auto scores = std::min(held.logprobs.size(), continuation.generated_kept -
                                                                       request->hold_begin.value());
                delta.logprobs.assign(held.logprobs.begin(),
                                      held.logprobs.begin() + static_cast<std::ptrdiff_t>(scores));
            }
            request->held_reasoning.clear();
            PublishedOutput output;
            if (!delta.text.empty() || !delta.logprobs.empty()) {
                output.push_back(std::move(delta));
            }
            append_output(request, std::move(output));
        }

        request->budget.emplace(plan.effective_output_tokens, limit);
        // Attempt positions keep counting from the attempt's first token across the cut.
        request->attempt_begin    = request->generated.size() - continuation.kept.size();
        request->segment_begin    = request->generated.size();
        request->continued_tokens = std::move(continuation.kept);
        request->short_loops      = ShortLoopGuard(request->continued_tokens.size());
        request->reasoning_cycle  = {};
        request->prompt           = std::move(prompt);
        request->output           = std::move(session);
        request->recovery_pending = false;
        // The rest of the request needs at most the envelope of a fresh one with its allowance.
        request->remaining_service_work =
            std::max(request->remaining_service_work, plan.service_work_quanta);
        request->replacement_cause =
            closed ? std::string_view{"reasoning_loop_closed"} : short_loop_cause(loop.kind);
        publish_short_loop(request, RecoveryEventKind::LoopCut, request->replacement_cause, loop,
                           continuation.generated_kept);
    }

    // Starts a fresh attempt from a retry prompt.
    void start_replacement(const std::shared_ptr<Request>& request, PreparedPrompt prompt,
                           OutputSession session, const RequestPlanSummary& plan,
                           std::span<const ChatMessage> insert, std::uint32_t attempt,
                           const ResolvedSamplingParameters& sampling) {
        const auto prompt_tokens = prompt.summary().prompt_tokens;
        request->previous_reasoning_tokens += request->output.reasoning_tokens();
        if (request->recovery_context->has_repeated_tool_history() &&
            attempt < request->recovery_context->attempt_bound() && !request->tool_escalation) {
            append_recovery_feedback(request->prior_recovery_feedback, insert);
        }
        replace_attempt_budget(*request, plan);
        request->prompt                   = std::move(prompt);
        request->output                   = std::move(session);
        request->resident_prompt_tokens   = prompt_tokens;
        request->recovery.attempts        = attempt;
        request->recovery.tool_free_retry = request->tool_escalation;
        set_recovery_outcome(*request,
                             request->recovery_tool_cycle.action == ToolCycleAction::Nudge
                                 ? RecoveryOutcome::Nudged
                                 : RecoveryOutcome::Retried,
                             request->recovery_cause, request->recovery_tool_cycle);
        request->recovery_sampling        = sampling;
        request->recovery_pending         = false;
        request->attempt_cycle_exclusions = 0;
        request->exclusion_positions      = {};
        request->replacement_cause        = request->recovery_cause;
        publish_recovery(request, RecoveryEventKind::RetryStarted, request->recovery_cause);
        if (request->output.in_reasoning() && !request->reasoning.empty()) {
            PublishedOutput separator;
            separator.push_back(OutputDelta{OutputChannel::Reasoning, "\n\n"});
            append_output(request, std::move(separator));
        }
        request->recovery_reasoning_begin = request->reasoning.size();
        request->reasoning_cycle          = {};
        request->content_cycle            = {};
        request->tool_content_cycle.reset();
        request->short_loops = {};
        request->continued_tokens.clear();
        request->segment_begin          = request->generated.size();
        request->guard_repeated_content = generation_recovery_;
        request->forced_tool_attempt    = false;
    }

    void queue_recovery(const std::shared_ptr<Request>& request) {
        invalidate_lane_plans(*request->lane);
        request->decode_ready     = false;
        request->recovery_pending = true;
        recovery_queue_.push_back(request);
        signal_control();
    }

    [[nodiscard]] bool start_generation_recovery() {
        if constexpr (kGenerationRecovery) {
            return start_queued_recovery();
        } else {
            return false;
        }
    }

    [[nodiscard]] bool start_queued_recovery() {
        for (auto remaining = recovery_queue_.size(); remaining != 0; --remaining) {
            auto request = std::move(recovery_queue_.front());
            recovery_queue_.pop_front();
            if (growth_priority_ != 0 && request->id != growth_priority_) {
                recovery_queue_.push_back(request);
                continue;
            }
            if (!request->lane && request->recovery_pending) {
                recovery_queue_.push_back(request);
                continue;
            }
            if (!request->lane || slots_[*request->lane] != request || !request->recovery_pending) {
                continue;
            }
            const auto lane = *request->lane;
            try {
                start_recovery_attempt(request, lane);
                if (request->recovery_waiting_resources) {
                    recovery_queue_.push_back(request);
                    return false;
                }
            } catch (...) {
                // A nested admit_complete or failed-restore fallback may already have
                // failed the request before rethrowing; only classify it then.
                const std::exception_ptr error = std::current_exception();
                if (request_done(*request)
                        ? !is_request_local_error(error)
                        : !fail_admitted_request(request, request->lane.value_or(lane), error)) {
                    throw;
                }
            }
            return true;
        }
        return false;
    }

    [[nodiscard]] static bool request_done(Request& request) {
        std::lock_guard lock(request.mutex);
        return request.done;
    }

    // One retry from its committed lane. The lane, prompt, and output session are mutated
    // in stages, so any exception leaves cleanup to the caller's per-request boundary.
    void start_recovery_attempt(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        // Do not re-render a long retry prompt every decode round while its source is in flight.
        if (request->recovery_source_retained && !instance_.program->kv_ram_copies_ready()) {
            if (!nothing_else_runnable()) { return; }
            instance_.program->wait_kv_ram_copies();
        }
        const auto attempt      = request->recovery.attempts + 1;
        const bool before_close = request->retry_before_forced_close;
        const bool cutting      = request->loop_cut.has_value();
        // The lane keeps its settled attempt until the replacement is funded, and resumes it if
        // no funding exists.
        const bool optional_retry = before_close || cutting;
        const auto cause          = before_close ? std::string_view{"repeated_reasoning"}
                                    : cutting    ? short_loop_cause(request->loop_cut->kind)
                                                 : std::string_view{request->recovery_cause};
        const auto reject_retry   = [&](std::string_view detail) {
            if (optional_retry) {
                // No retry was funded. The still-active lane samples its forced close next, or
                // keeps decoding the loop.
                if (cutting) { leave_short_loop(request); }
                request->retry_before_forced_close  = false;
                request->recovery_pending           = false;
                request->recovery_waiting_resources = false;
                request->retained_reclaim_pending   = false;
                request->growth_blocked             = false;
                request->pending_recovery_claim.reset();
                request->decode_ready = true;
            } else {
                recovery_exhausted(request, std::string(detail));
            }
        };
        // An already isolated history edit stays disposable even when funding cannot retire
        // its active lane until a replacement fits.
        auto execution        = request->options.execution;
        execution.cache_write = execution.cache_write && !request->edited_tool_retry;
        [[maybe_unused]] LoopContinuation continuation;
        if constexpr (kShortLoopCuts) {
            if (cutting) {
                auto prepared = prepare_loop_continuation(*request, lane);
                if (!prepared) {
                    reject_retry(kRecoveryPrologueExhausted);
                    return;
                }
                continuation = std::move(*prepared);
            }
        }
        const auto replacement_tokens =
            cutting ? continuation.output_tokens : retry_output_tokens(*request);
        if (replacement_tokens == 0) {
            reject_retry(kRecoveryOutputSpent);
            return;
        }
        // Protocols with a reasoning item followed by a text item cannot reopen analysis.
        const bool streamed_content_scores =
            request->delivery == OutputDelivery::Streaming && !request->content_logprobs.empty();
        const bool can_reason = !has_streamed_prose(*request) && !streamed_content_scores;
        execution.requested_output_tokens   = replacement_tokens;
        execution.reservation_window_tokens = 8192;
        // Keep the request's reuse setting. capture stays off so a retry does not
        // pin its frontier as a turn rollback.
        execution.capture_context_checkpoint = false;
        execution.suppressed_token_count     = 0;
        if (request->nonthinking_recovery && !request->reasoning_limit_recovery &&
            !request->tool_escalation && request->capped_nudge_period == 0) {
            execution.sampling = Frontend::replay_recovery_sampling(execution.sampling);
        }

        const bool reuse_enabled = execution.allow_prefix_reuse && !execution.force_cold_prefill;
        bool lane_retained       = !optional_retry && !chunked_execution_ && reuse_enabled &&
                                   instance_.program->retain_reusable_lane(lane);
        release_planning_state(request);

        const auto started = Clock::now();
        const auto calls   = cutting ? std::span<const ToolCall>{}
                             : cause == "duplicate_tool_call" || cause == "tool_loop_nudge" ||
                                     request->tool_escalation
                                 ? request->output.tool_calls()
                                 : std::span<const ToolCall>{};
        std::vector<ChatMessage> insert;
        std::optional<PreparedPrompt> spliced;
        if (cutting) {
            spliced = std::move(continuation.prompt);
        } else {
            std::vector<TokenId> prefix;
            // The frontends re-render rejected batches in their native format. A first nudge
            // retains the original history, so the normal exact suffix path can reuse its KV.
            if (calls.empty()) {
                std::uint32_t ignored_frontier = 0;
                const bool copied              = instance_.program->copy_reusable_prompt(
                    lane, request->resident_prompt_tokens, prefix, ignored_frontier);
                std::vector<TokenId> original_prefix;
                if (!copied) {
                    auto rebuilt =
                        instance_.loaded->frontend.prepare(request->recovery_context->input());
                    if (!rebuilt) { throw std::logic_error("recovery rebuilt an empty prompt"); }
                    const std::span<const TokenId> rebuilt_ids = rebuilt.token_ids();
                    original_prefix.assign(rebuilt_ids.begin(), rebuilt_ids.end());
                }
                const auto selected = recovery_splice_prefix(
                    copied ? std::span<const TokenId>(prefix) : std::span<const TokenId>{},
                    original_prefix);
                if (selected.data() != prefix.data()) { prefix = std::move(original_prefix); }
            }
            insert = request->recovery_context->recovery_insert(
                calls, attempt,
                request->tool_escalation         ? RecoveryNotice::ToolLoopEscalation
                : cause == "tool_loop_nudge"     ? RecoveryNotice::ToolLoopNudge
                : cause == "reasoning_limit"     ? RecoveryNotice::ReasoningLimit
                : cause == "reasoning_replay"    ? RecoveryNotice::ReasoningReplay
                : cause == "repeated_content"    ? RecoveryNotice::RepeatedContent
                : cause == "tool_schema_invalid" ? RecoveryNotice::ToolSchemaRejected
                                                 : RecoveryNotice::RepeatedReasoning,
                before_close ? 0 : request->recovery_tool_cycle.period);
            spliced = instance_.loaded->frontend.splice_recovery_prompt(
                std::move(prefix), request->recovery_context->input(), insert,
                request->recovery_context,
                request->recovery_context->input().options.enable_thinking &&
                    !request->nonthinking_recovery && can_reason,
                request->prior_recovery_feedback,
                request->tool_escalation ? RecoveryOutputMode::TextOnly
                                         : RecoveryOutputMode::Native,
                request->tool_history_edits);
        }
        request->recovery.prepare_seconds +=
            std::chrono::duration<double>(Clock::now() - started).count();

        const auto route_of = [&](bool splice_accepted, bool budget_ok, std::uint32_t resident,
                                  bool can_admit, std::uint32_t ram, std::uint32_t disk) {
            return route_recovery_prefill(RecoveryPrefillInput{
                .splice_accepted          = splice_accepted,
                .allow_prefix_reuse       = execution.allow_prefix_reuse,
                .force_cold_prefill       = execution.force_cold_prefill,
                .lane_retained            = lane_retained,
                .resident_reusable_tokens = resident,
                .can_admit_lane           = can_admit,
                .output_budget_preserved  = budget_ok,
                .ram_reusable_tokens      = ram,
                .disk_reusable_tokens     = disk,
            });
        };
        if (!spliced) {
            const auto decision = route_of(false, true, 0, true, 0, 0);
            reject_retry(decision.detail);
            return;
        }

        const std::uint32_t spliced_tokens = spliced->summary().prompt_tokens;
        const bool budget_ok =
            recovery_output_budget_preserved(spliced_tokens, context_capacity_, replacement_tokens);
        if (!budget_ok) {
            const auto decision = route_of(true, false, 0, true, 0, 0);
            reject_retry(decision.detail);
            return;
        }

        auto session = cutting
                           ? std::move(continuation.session)
                           : instance_.loaded->frontend.make_output_session(
                                 *spliced, request->options.stop, request->options.output,
                                 generation_recovery_, &request->output, reasoning_limit_action_);
        // A continuation already published part of its attempt through this session.
        if (!cutting) { configure_publication_accounting(*request, session); }
        configure_output_suppression(session, execution, !session.model_stop_tokens_allowed());
        if (continuation.excluded_token) {
            // Only the first sample leaves the cycle; its settlement clears the exclusion.
            suppress_token(execution, *continuation.excluded_token);
        }
        if (cutting) {
            // Sampling is keyed by seed and position, and the continuation samples again at
            // positions where the loop was drawn.
            ++execution.sampling.seed;
        }
        auto base               = instance_.program->plan_request_base(*spliced, execution);
        bool isolate_tool_retry = false;
        std::optional<Plan> lane_plan;
        if constexpr (requires { Program::isolate_edited_tool_retries; }) {
            if (Program::isolate_edited_tool_retries && !optional_retry &&
                (request->edited_tool_retry || !calls.empty())) {
                // A retry with an exact resident suffix can keep the source's turn checkpoint.
                // Otherwise do not let the edited conversation replace the original cache entry.
                isolate_tool_retry = request->edited_tool_retry || !lane_retained ||
                                     request->recovery_source_retained;
                if (!isolate_tool_retry) {
                    lane_plan = instance_.program->plan_request_for_lane(lane, *spliced, base);
                    // A matching writable continuation can grow in place. Its current fit
                    // does not decide isolation: retained victims may fund the growth.
                    isolate_tool_retry =
                        !execution.cache_write || lane_plan->summary().reusable_prompt_tokens == 0;
                }
                if (isolate_tool_retry) {
                    if (execution.cache_write) {
                        execution.cache_write = false;
                        base = instance_.program->plan_request_base(*spliced, execution);
                    }
                    lane_retained = false;
                    lane_plan.reset();
                }
            }
        }
        if (base.summary().effective_output_tokens != replacement_tokens) {
            reject_retry(kRecoveryBudgetExhausted);
            return;
        }
        if (chunked_execution_) {
            const auto& summary = base.summary();
            if (!admission_resources_fit(summary.lifetime_admission,
                                         request->completion_resources)) {
                throw std::logic_error(
                    "recovery lifetime exceeds its admitted completion envelope");
            }
            request->recovery_window = {summary.admission, summary.window_output_tokens,
                                        summary.suspension_bytes};
            if (!post_release_fits(summary.admission, request.get(), {})) {
                if (optional_retry) {
                    reject_retry(kRecoveryKvExhausted);
                    return;
                }
                request->recovery_waiting_resources = true;
                request->growth_blocked             = true;
                request->retained_reclaim_pending   = false;
                return;
            }
            // Free retained lanes still hold pool pages the accounting above does not see:
            // capture and release them before the retry reserves, or wait for their copies.
            // The live image keeps its current credit until the pages are secured.
            const auto reclaim =
                reclaim_retained_kv(lane, summary.admission, false, nothing_else_runnable());
            if (reclaim != RetainedReclaim::Fits) {
                if (optional_retry) {
                    if (reclaim == RetainedReclaim::Short) {
                        reject_retry(kRecoveryKvExhausted);
                        return;
                    }
                    // Keep the settled lane and claim its replacement window until the
                    // retained victim's capture fences. No live suspension is needed.
                    request->pending_recovery_claim = summary.admission;
                }
                // Recovery runs only without a copy-hold, so a Short reclaim leaves the retry an
                // ordinary blocked lane that KV-pressure planning may fund.
                request->recovery_waiting_resources = true;
                request->growth_blocked             = true;
                request->retained_reclaim_pending   = reclaim == RetainedReclaim::Pending;
                return;
            }
            if (!request->completion_member && !instance_.program->reserve_suspension_credit(
                                                   request->id, summary.suspension_bytes)) {
                if (optional_retry) {
                    reject_retry(kRecoveryKvExhausted);
                    return;
                }
                request->recovery_waiting_resources = true;
                request->growth_blocked             = true;
                request->retained_reclaim_pending   = false;
                return;
            }
            request->retained_reclaim_pending   = false;
            request->recovery_waiting_resources = false;
            if (growth_priority_ == request->id) growth_priority_ = 0;
            request->growth_blocked       = false;
            request->window_output_tokens = summary.window_output_tokens;
            request->window_budget_origin = replacement_tokens;
            request->resumed_at_output    = 0;
            request->suspension_bytes     = summary.suspension_bytes;
            request->admission_resources  = summary.admission;
            request->pending_recovery_claim.reset();
            lane_retained =
                !optional_retry && reuse_enabled && instance_.program->retain_reusable_lane(lane);
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            cancel_lane(lane);
            return;
        }

        const auto previous    = instance_.program->generation_timings_lane(lane);
        const auto speculative = instance_.program->speculative_stats_lane(lane);
        bool forked_retry      = false;
        if (!chunked_execution_) {
            const auto& resources = base.summary().admission;
            if (isolate_tool_retry) {
                // Rejected funding must leave the untouched continuation available to the client.
                request->recovery_source_retained = instance_.program->has_retained_lane(lane);
            }
            // Terminal peers may have trimmed their pages while waiting to retry, but their
            // entitlements still belong to them. Check both ledgers before reclaiming any pages.
            if (!post_release_fits(resources, request.get(), {}) ||
                !recovery_preserves_admission_frontier(*request, resources)) {
                reject_retry(kRecoveryKvExhausted);
                return;
            }
            const auto ancestor  = protected_retry_ancestor(*request);
            const bool may_block = nothing_else_runnable();
            RetryDestination dest{lane, RetainedReclaim::Short};
            if (isolate_tool_retry) {
                dest = fund_edited_tool_retry(lane, resources, !request->edited_tool_retry,
                                              ancestor, may_block);
            } else {
                if (!execution.cache_write && lane_retained) {
                    lane_plan = instance_.program->plan_request_for_lane(lane, *spliced, base);
                    if (lane_plan->summary().reusable_prompt_tokens != 0) {
                        if (const auto spare = retry_spare_lane(ancestor)) {
                            dest = {*spare, reclaim_retained_kv(*spare, resources, true, may_block,
                                                                ancestor)};
                        }
                        forked_retry = dest.reclaim != RetainedReclaim::Short;
                    }
                    if (!forked_retry) {
                        // Rebuild on the disposable branch's own lane, never its ancestor.
                        lane_retained = false;
                        lane_plan.reset();
                    }
                }
                if (!forked_retry) {
                    dest = {lane, reclaim_retained_kv(lane, resources, false, may_block, ancestor)};
                }
            }
            if (dest.reclaim == RetainedReclaim::Pending) {
                request->pending_recovery_claim     = resources;
                request->recovery_waiting_resources = true;
                return;
            }
            if (dest.reclaim == RetainedReclaim::Short) {
                reject_retry(kRecoveryKvExhausted);
                return;
            }
            if (dest.lane != lane) {
                if (forked_retry) {
                    try {
                        instance_.program->fork_retained_lane(dest.lane, lane, lane_plan.value());
                    } catch (...) {
                        instance_.program->abort_lane(dest.lane);
                        throw;
                    }
                    release_recovery_lane(lane);
                    invalidate_lane_plans(lane);
                } else {
                    remember_retry_ancestor(*request, lane);
                }
                slots_[dest.lane] = std::move(slots_[lane]);
                invalidate_lane_plans(dest.lane);
                lane          = dest.lane;
                request->lane = lane;
            }
            request->admission_resources = resources;
            request->pending_recovery_claim.reset();
            if (isolate_tool_retry) {
                request->recovery_source_retained = false;
                request->edited_tool_retry        = true;
            }
        }

        if (optional_retry) {
            // Commit the replacement only after it has KV and output funding.
            lane_retained = reuse_enabled && instance_.program->retain_reusable_lane(lane);
        }
        if (before_close) {
            request->retry_before_forced_close = false;
            discard_replacement(request);
            request->recovery.discarded_reasoning_tokens += request->output.reasoning_tokens();
            request->recovery_cause      = cause;
            request->recovery_tool_cycle = {};
            publish_recovery(request, RecoveryEventKind::RetryTriggered, cause);
        }
        std::uint32_t resident = 0;
        bool can_admit         = true;
        if (lane_retained) {
            if (!lane_plan) {
                lane_plan = instance_.program->plan_request_for_lane(lane, *spliced, base);
            }
            resident  = lane_plan->summary().reusable_prompt_tokens;
            can_admit = forked_retry || instance_.program->can_admit_lane(lane, *lane_plan);
        }
        auto decision = route_of(true, true, resident, can_admit, 0, 0);
        if (decision.route == RecoveryPrefillRoute::Exhaust) {
            recovery_exhausted(request, std::string(decision.detail));
            return;
        }
        std::optional<Plan> ram_plan;
        std::optional<Plan> disk_plan;
        if (decision.route == RecoveryPrefillRoute::Cold && reuse_enabled) {
            ram_plan = optional_host_reuse_plan(
                [&] { return instance_.program->plan_ram_reuse(*spliced, base); });
            disk_plan = optional_host_reuse_plan(
                [&] { return instance_.program->plan_disk_reuse(*spliced, base); });
            const auto host_tokens = [](const std::optional<Plan>& plan, PrefixReuseSource source,
                                        bool ram_source) -> std::uint32_t {
                if (!plan) { return 0; }
                const RequestPlanSummary& summary = plan->summary();
                if (summary.reusable_prompt_tokens == 0 || summary.reuse_source != source) {
                    return 0;
                }
                if ((ram_source ? summary.ram_entry_id : summary.disk_entry_id) == 0) { return 0; }
                return summary.reusable_prompt_tokens;
            };
            decision = route_of(true, true, resident, can_admit,
                                host_tokens(ram_plan, PrefixReuseSource::HostRam, true),
                                host_tokens(disk_plan, PrefixReuseSource::HostDisk, false));
        }
        request->recovery_waiting_resources = false;
        if (!replaced_prompt(*request)) { request->initial_timings = previous; }
        request->previous_decode_seconds += previous.decode_seconds;
        add_speculative(request->previous_speculative, speculative);
        if (cutting) {
            // A later cut or plan must not return to the random numbers used so far.
            request->options.execution.sampling.seed = execution.sampling.seed;
            commit_loop_cut(request, std::move(continuation), std::move(*spliced),
                            std::move(session), base.summary());
        } else {
            start_replacement(request, std::move(*spliced), std::move(session), base.summary(),
                              insert, attempt, execution.sampling);
        }
        request->stop_suppression_active = !request->output.model_stop_tokens_allowed();
        // Synchronize against the retry plan's sampler state, not the failed attempt's.
        // The first prefill sample can already close reasoning.
        request->options.execution.suppressed_token_ids   = execution.suppressed_token_ids;
        request->options.execution.suppressed_token_count = execution.suppressed_token_count;

        using Route = RecoveryPrefillRoute;
        switch (decision.route) {
        case Route::ResidentSuffix: {
            const auto first = begin_recovery_prefill(request, lane, std::move(lane_plan.value()));
            resolve_recovery_prefill(request, first);
            return;
        }
        case Route::HostRam:
        case Route::HostDisk: {
            release_recovery_lane(lane);
            const bool ram = decision.route == Route::HostRam;
            if (!hold_recovery_restore(
                    request, lane, ram,
                    ram ? std::move(ram_plan.value()) : std::move(disk_plan.value()), base,
                    execution.cache_write ? CacheReadIntent::Consume : CacheReadIntent::Fork)) {
                recovery_cold_prefill(request, lane, base);
            }
            return;
        }
        case Route::Cold:
            recovery_cold_prefill(request, lane, base);
            return;
        case Route::Exhaust:
            throw std::logic_error("recovery exhaust must stop before prefill");
        }
    }

    [[nodiscard]] bool clean_retries_forbidden(const Request& request) const noexcept {
        return reasoning_limit_action_ == ReasoningLimitAction::Close &&
               request.output.reasoning_limit_stats().forced_closes != 0;
    }

    bool recover_persistent_reasoning(const std::shared_ptr<Request>& request,
                                      PublishedOutput& published, FinishReason reason) {
        if (!request->guard_repeated_reasoning || clean_retries_forbidden(*request)) {
            return false;
        }
        if (reason == FinishReason::OutputLimit || reason == FinishReason::ContextCapacity) {
            // A terminal preview clears the pending close; the current attempt's ledger
            // still tells us whether the reasoning cap coincided with the length limit.
            const auto limit = request->output.reasoning_limit_stats();
            if (limit.budget_tokens != 0 && limit.used_tokens >= limit.budget_tokens) {
                return false;
            }
        }
        const bool detected   = request->reasoning_cycle.detected();
        const auto exclusions = request->attempt_cycle_exclusions;
        const auto close      = request->output.reasoning_limit_forced_close_token();
        if (reason == FinishReason::None && close) {
            // The cap lowers the evidence threshold, but the native close still wins if
            // the caller stops on it or a replacement cannot be funded.
            if ((!detected && exclusions == 0) || !request->recovery_context ||
                !request->content.empty() || request->tool_escalation ||
                request->recovery.attempts >= maximum_recovery_attempts()) {
                return false;
            }
            // The close can also complete a stop string by flushing pending reasoning bytes.
            const auto decision =
                request->output.preview(std::span(&*close, 1), request->budget->remaining(),
                                        request->budget->limit_reason());
            request->output.discard_preview();
            if (decision.finish_reason == FinishReason::StopToken ||
                decision.finish_reason == FinishReason::StopString) {
                return false;
            }
            append_output(request, std::move(published));
            request->retry_before_forced_close = true;
            queue_recovery(request);
            return true;
        }
        if ((!detected && exclusions < kReasoningCycleRetryExclusions) ||
            (reason != FinishReason::None &&
             !generation_recovery_allowed_at_finish(reason, request->generated,
                                                    request->options.stop))) {
            return false;
        }
        return recover_unpublished_attempt(request, published, "repeated_reasoning");
    }

    bool recover_unpublished_attempt(const std::shared_ptr<Request>& request,
                                     PublishedOutput& published, std::string_view cause) {
        if (request->reasoning_limit_recovery && !generation_recovery_ &&
            cause != "reasoning_limit") {
            discard_replacement(request);
            recovery_exhausted(request, "reasoning-limit replacement failed validation", cause);
            return true;
        }
        if (cause == "reasoning_limit") { request->reasoning_limit_recovery = true; }
        if (cause == "reasoning_replay" || cause == "reasoning_limit") {
            request->nonthinking_recovery = true;
        }
        discard_replacement(request);
        // A confirmed failed attempt cannot publish its answer/tool tail. Genuine
        // reasoning remains visible; the next attempt is separated explicitly.
        PublishedOutput reasoning;
        for (auto& delta : published) {
            if (delta.channel == OutputChannel::Reasoning) reasoning.push_back(std::move(delta));
        }
        published = std::move(reasoning);
        append_output(request, std::move(published));
        request->recovery.discarded_tool_calls +=
            static_cast<std::uint32_t>(request->output.tool_calls().size());
        request->recovery.discarded_reasoning_tokens += request->output.reasoning_tokens();
        if (request->tool_escalation) {
            recovery_exhausted(
                request, "tool-free replacement failed validation: " + std::string(cause), cause);
            return true;
        }
        request->recovery_cause      = cause;
        request->recovery_tool_cycle = {};
        if (clean_retries_forbidden(*request)) {
            recovery_exhausted(
                request, "invalid continuation; clean retry is disabled by the reasoning limit",
                cause);
            return true;
        }
        publish_recovery(request, RecoveryEventKind::RetryTriggered, request->recovery_cause);
        if (!request->recovery_context || has_streamed_prose(*request)) {
            recovery_exhausted(request,
                               "generation intervention has no supported unpublished retry context",
                               cause);
            return true;
        }
        if (request->recovery.attempts >= maximum_recovery_attempts()) {
            recovery_exhausted(request, std::string(kRecoveryRetryLimitExhausted));
            return true;
        }
        queue_recovery(request);
        return true;
    }

    bool recover_reasoning_limit(const std::shared_ptr<Request>& request,
                                 PublishedOutput& published, FinishReason reason) {
        // A terminal stop/output/context decision wins over a pending intervention.
        // The output session retains this flag across funded KV-window suspension.
        if (reason != FinishReason::None || request->cancelled.load(std::memory_order_acquire) ||
            !request->output.reasoning_limit_retry_required()) {
            return false;
        }
        if (request->output.reasoning_limit_stats().retries != 0) {
            throw std::logic_error("reasoning limit requested a second budget retry");
        }
        return recover_unpublished_attempt(request, published, "reasoning_limit");
    }

    bool filter_reasoning_replay(const std::shared_ptr<Request>& request,
                                 PublishedOutput& published, FinishReason reason) {
        const bool caller_terminated =
            reason != FinishReason::None && !generation_recovery_allowed_at_finish(
                                                reason, request->generated, request->options.stop);
        auto publication = request->output.filter_reasoning_replay(std::move(published), reason,
                                                                   caller_terminated);
        published        = std::move(publication.output);
        request->recovery.framing_repairs += publication.framing_repairs;
        request->recovery.discarded_content_tokens += publication.discarded_content_tokens;
        request->withheld_content_tokens -=
            std::min(request->withheld_content_tokens, publication.discarded_content_tokens);
        if (publication.discarded_content_tokens != 0) {
            if (request->recovery_cause.empty()) { request->recovery_cause = "reasoning_replay"; }
            publish_recovery(request, RecoveryEventKind::ReplayDiscarded, "reasoning_replay");
        }
        if (!publication.retry_required || caller_terminated) { return false; }
        return recover_unpublished_attempt(request, published, "reasoning_replay");
    }

    void observe_repetition(const std::shared_ptr<Request>& request,
                            std::span<const TokenId> tokens) {
        const auto channels = request->output.preview_token_channels();
        if (request->nonthinking_recovery && request->recovery.attempts != 0) {
            request->withheld_content_tokens += static_cast<std::uint32_t>(
                std::count(channels.begin(), channels.end(), OutputChannel::Content));
        }
        if constexpr (kGenerationRecovery) {
            if (request->guard_repeated_reasoning) {
                request->reasoning_cycle.observe(tokens, channels, OutputChannel::Reasoning,
                                                 instance_.loaded->frontend.digit_tokens());
            }
        }
        if constexpr (kShortLoopCuts) {
            if (request->guard_short_loops) {
                request->short_loops.observe(tokens, channels,
                                             request->output.preview_in_tool_block());
            }
        }
        if constexpr (kHiddenContentCloses) {
            // Withheld text is bounded and may never be published, so it is no evidence of an
            // answer loop: a loop in it ends the turn at the hidden close.
            if (request->output.withholds_content()) { return; }
        }
        if (!request->guard_repeated_content) { return; }
        const bool free_text = request->output.preview_free_text_content();
        if constexpr (kContentLoopToolCall) {
            auto& early = request->tool_content_cycle;
            if (request->output.preview_content_loop_tools_enabled()) {
                if (!free_text) {
                    early.reset();
                    return;
                }
                if (!early) { early = std::make_unique<RepeatedChannelSpan<RepeatedAnswerSpan>>(); }
                early->observe(tokens, channels, OutputChannel::Content, {}, [&](TokenId token) {
                    return instance_.loaded->frontend.token_bytes(token);
                });
                return;
            }
            early.reset();
        }
        if (!free_text) {
            // Literal closing markup may still be argument data; stop watching this response.
            request->guard_repeated_content = false;
            request->content_cycle          = {};
            return;
        }
        request->content_cycle.observe(tokens, channels, OutputChannel::Content);
    }

    // A settled, nonterminal proof can redirect the next sample without changing KV or
    // retracting output. The attempt remains subject to the ordinary tool grammar and budget.
    bool handle_repeated_content(const std::shared_ptr<Request>& request, bool can_continue) {
        const bool early = request->tool_content_cycle && request->tool_content_cycle->detected();
        if (!request->guard_repeated_content || (!early && !request->content_cycle.detected())) {
            return false;
        }
        if constexpr (kContentLoopToolCall) {
            if (early && can_continue && !request->recovery.forced_tool_call &&
                request->output.arm_content_loop_tool_call(request->budget->remaining())) {
                request->recovery.forced_tool_call = true;
                request->forced_tool_attempt       = true;
                request->tool_content_cycle.reset();
                publish_recovery(request, RecoveryEventKind::ForcedToolCall, "repeated_content");
                return false;
            }
        }
        if (!request->recovery.forced_tool_call && request->nonthinking_recovery &&
            request->content.empty()) {
            PublishedOutput unpublished;
            return recover_unpublished_attempt(request, unpublished, "repeated_content");
        }
        // Prose may already be visible. Preserve it and report an explicit
        // failure rather than concatenating a replacement or claiming success.
        recovery_exhausted(request,
                           "persistent repeated answer text; published content cannot be retried",
                           "repeated_content");
        return true;
    }

    void finish_generation(const std::shared_ptr<Request>& request, FinishReason reason,
                           StopTokenKind stop_token_kind) {
        if (request->tool_escalation) {
            if (generation_recovery_allowed_at_finish(reason, request->generated,
                                                      request->options.stop)) {
                if (!request->output.has_answer_content() || reason == FinishReason::OutputLimit ||
                    reason == FinishReason::ContextCapacity) {
                    discard_replacement(request);
                    recovery_exhausted(request,
                                       "tool-free replacement did not complete a text answer",
                                       "tool_loop_escalation");
                    return;
                }
                if (handle_repeated_content(request, false)) { return; }
            }
            if ((reason == FinishReason::StopToken || reason == FinishReason::StopString) &&
                request->output.has_answer_content()) {
                set_recovery_outcome(*request, RecoveryOutcome::ToolFreeAnswer,
                                     request->recovery_cause, request->recovery_tool_cycle);
            }
            complete_success(request, reason, stop_token_kind);
            return;
        }
        if (request->reasoning_limit_recovery &&
            (reason == FinishReason::OutputLimit || reason == FinishReason::ContextCapacity)) {
            discard_replacement(request);
            recovery_exhausted(request,
                               "reasoning-limit replacement exhausted its original output budget",
                               "output_budget");
            return;
        }
        if (!generation_recovery_allowed_at_finish(reason, request->generated,
                                                   request->options.stop)) {
            complete_success(request, reason, stop_token_kind);
            return;
        }
        const auto calls = request->output.tool_calls();
        if (request->reasoning_limit_recovery && calls.empty() &&
            !request->output.has_answer_content()) {
            discard_replacement(request);
            recovery_exhausted(request,
                               "reasoning-limit replacement ended without an answer or "
                               "complete tool call",
                               "reasoning_limit");
            return;
        }
        if (request->capped_nudge_period != 0 && calls.empty() &&
            !request->output.has_answer_content() && request->content.empty() &&
            reason == FinishReason::StopToken) {
            discard_replacement(request);
            recovery_exhausted(request,
                               "capped nudge ended without an answer or complete tool call");
            return;
        }
        if (request->nonthinking_recovery && request->recovery.attempts != 0 &&
            (reason == FinishReason::OutputLimit || reason == FinishReason::ContextCapacity) &&
            calls.empty() &&
            std::none_of(request->withheld_replacement.begin(), request->withheld_replacement.end(),
                         [](const auto& delta) {
                             return delta.channel == OutputChannel::Content &&
                                    std::any_of(
                                        delta.text.begin(), delta.text.end(),
                                        [](unsigned char byte) { return std::isspace(byte) == 0; });
                         })) {
            discard_replacement(request);
            recovery_exhausted(
                request, "replacement exhausted its budget without answer or complete tool call",
                "output_budget");
            return;
        }
        if (handle_repeated_content(request, false)) { return; }
        if (calls.empty() && request->forced_tool_attempt) {
            recovery_exhausted(request, "forced DSML opener did not produce a complete tool call",
                               "repeated_content");
            return;
        }
        const auto reasoning =
            std::string_view(request->reasoning).substr(request->recovery_reasoning_begin);
        auto proof        = tool_cycle_action(*request, calls, reasoning);
        const bool capped = clean_retries_forbidden(*request);
        if (capped && proof.action != ToolCycleAction::Publish &&
            proof.action != ToolCycleAction::Affirm) {
            // Give a capped attempt one native correction, even if it used both ordinary
            // retries. Never nudge the replacement again or disarm an affirmed poll.
            proof.action = request->capped_nudge_period == 0 ? ToolCycleAction::Nudge
                                                             : ToolCycleAction::Escalate;
        }
        const auto action = proof.action;
        if (action == ToolCycleAction::Affirm) {
            set_recovery_outcome(*request, RecoveryOutcome::AffirmedRepeat, "tool_loop_nudge",
                                 proof);
        } else if (action != ToolCycleAction::Publish) {
            request->recovery_tool_cycle = proof;
            discard_replacement(request);
            request->recovery.discarded_tool_calls += static_cast<std::uint32_t>(calls.size());
            request->recovery.discarded_reasoning_tokens += request->output.reasoning_tokens();
            request->recovery_cause = action == ToolCycleAction::Escalate ? "tool_loop_escalation"
                                      : action == ToolCycleAction::Nudge  ? "tool_loop_nudge"
                                                                          : "duplicate_tool_call";
            publish_recovery(request, RecoveryEventKind::RetryTriggered, request->recovery_cause);
            if (action == ToolCycleAction::Nudge) {
                request->nudged_tool_proofs.set(proof.period - 1);
                if (capped) { request->capped_nudge_period = proof.period; }
            } else {
                request->tool_history_edits.set(proof.period - 1);
            }
            request->tool_escalation = action == ToolCycleAction::Escalate;
            request->nonthinking_recovery |= request->tool_escalation || capped;
            queue_recovery(request);
            return;
        }
        if (request->forced_tool_attempt && action == ToolCycleAction::Publish) {
            set_recovery_outcome(*request, RecoveryOutcome::ForcedToolCall, "repeated_content");
        }
        complete_success(request, reason, stop_token_kind);
    }

    void record_tool_diagnostic(const std::shared_ptr<Request>& request,
                                ToolGrammarDiagnostic diagnostic, std::span<const TokenId> tokens,
                                ToolTokenSource source) {
        constexpr std::size_t window = 32;
        tokens                       = tokens.last(std::min(tokens.size(), window));
        const auto history           = std::span<const TokenId>(request->generated);
        const auto recent = history.last(std::min(history.size(), window - tokens.size()));
        diagnostic.token_ids.assign(recent.begin(), recent.end());
        diagnostic.token_ids.insert(diagnostic.token_ids.end(), tokens.begin(), tokens.end());
        diagnostic.token_text.reserve(diagnostic.token_ids.size());
        for (const auto id : diagnostic.token_ids) {
            diagnostic.token_text.emplace_back(instance_.loaded->frontend.token_bytes(id));
        }
        if (!tokens.empty()) { diagnostic.source = source; }
        diagnostic.attempt = request->recovery.attempts + 1;
        request->tool_diagnostics.push_back(std::move(diagnostic));
    }

    void record_tool_truncation(const std::shared_ptr<Request>& request,
                                std::span<const TokenId> tokens = {},
                                std::uint32_t row_stride        = 1) {
        if constexpr (requires { request->output.take_tool_grammar_diagnostic(); }) {
            if (auto issue = request->output.take_tool_grammar_diagnostic()) {
                // A cancellation can retire an already rejected attempt before the queued retry
                // begins. Its remaining parser buffer does not represent another truncated block.
                if (request->recovery_pending && request->recovery_cause == "tool_schema_invalid") {
                    return;
                }
                const auto source =
                    tokens.empty()
                        ? ToolTokenSource::Decode
                        : tool_token_source(*request->lane,
                                            static_cast<std::uint32_t>(tokens.size() - 1),
                                            row_stride);
                request->tool_turn_truncated = true;
                issue->outcome               = "not_retried";
                record_tool_diagnostic(request, std::move(*issue), tokens, source);
            }
        }
    }

    [[nodiscard]] ToolTokenSource tool_token_source(std::uint32_t lane, std::uint32_t index,
                                                    std::uint32_t row_stride) const {
        if constexpr (requires { instance_.program->tool_token_source(lane, index, row_stride); }) {
            return instance_.program->tool_token_source(lane, index, row_stride);
        }
        return ToolTokenSource::Decode;
    }

    void fail_invalid_tool_output(const std::shared_ptr<Request>& request,
                                  std::span<const TokenId> tokens, FinishReason reason,
                                  ToolTokenSource source) {
        if constexpr (requires { request->output.take_tool_grammar_diagnostic(); }) {
            auto issue = request->output.take_tool_grammar_diagnostic();
            if (!issue) { throw std::logic_error("invalid tool preview has no diagnostic"); }
            request->output.discard_preview();
            const auto count = static_cast<std::uint32_t>(tokens.size());
            if (issue->cause == ToolGrammarIssue::FramingMismatch &&
                !request->forced_tool_attempt) {
                issue->outcome = "not_retried";
                record_tool_diagnostic(request, std::move(*issue), tokens, source);
                const auto error = std::make_exception_ptr(
                    RequestError(RequestErrorKind::ToolGrammarMismatch,
                                 "NInfer tool grammar/parser framing mismatch"));
                if (!fail_admitted_request(request, *request->lane, error)) {
                    std::rethrow_exception(error);
                }
                return;
            }
            const auto detail = issue->detail;
            // Both settlement paths handle their cancellation snapshot before previewing a row.
            // A later cancellation belongs to the next boundary, including a queued retry.
            const bool retry = generation_recovery_ && request->recovery_context &&
                               !request->forced_tool_attempt && !has_streamed_prose(*request) &&
                               !clean_retries_forbidden(*request) && !request->tool_escalation &&
                               reason == FinishReason::None &&
                               request->recovery.attempts < maximum_recovery_attempts() &&
                               request->budget->remaining() > count;
            issue->outcome   = retry ? "retried" : "exhausted";
            record_tool_diagnostic(request, std::move(*issue), tokens, source);
            // Usage and service work include the licensed failed prefix; Program state and
            // publication do not. Only exact prompt matches may resume a continuation.
            request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
            request->budget->commit(count);
            consume_service_work(request, count);
            if (retry) {
                PublishedOutput unpublished;
                (void)recover_unpublished_attempt(request, unpublished, "tool_schema_invalid");
            } else {
                recovery_exhausted(request, detail,
                                   request->forced_tool_attempt ? "repeated_content"
                                                                : "tool_schema_invalid");
            }
        } else {
            throw std::logic_error("output session reported an unsupported tool failure");
        }
    }

    bool resolve_prefill_sample(const std::shared_ptr<Request>& request,
                                const GeneratedRound& round) {
        const TokenId token      = round.tokens.front();
        const std::uint32_t lane = *request->lane;

        const std::span<const TokenId> tokens(&token, 1);
        const OutputDecision decision = request->output.preview(
            tokens, request->budget->remaining(), request->budget->limit_reason());
        if (decision.reject_generated_round) {
            throw std::logic_error(
                "non-speculative sampler selected a suppressed model stop token");
        }
        if (decision.accepted_tokens != 1) {
            throw std::logic_error("prefill output policy did not accept its licensed token");
        }
        if (decision.invalid_tool_output) {
            instance_.program->resolve_prefill_lane(lane, false);
            fail_invalid_tool_output(request, tokens, decision.finish_reason,
                                     ToolTokenSource::Decode);
            return true;
        }
        if (decision.finished()) { record_tool_truncation(request, tokens); }
        request->generated.push_back(token);
        instance_.program->resolve_prefill_lane(lane, decision.finished());
        request->budget->commit(1);
        ChannelLogprobs token_logprobs =
            collect_token_logprobs(*request, round.logprobs, 0, tokens);
        observe_repetition(request, tokens);
        auto published = commit_output_preview(request, std::move(token_logprobs));
        if (!decision.finished()) { synchronize_stop_suppression(request, lane); }
        if (!request->first_token) { request->first_token = Clock::now(); }
        if (recover_reasoning_limit(request, published, decision.finish_reason)) { return true; }
        if (filter_reasoning_replay(request, published, decision.finish_reason)) { return true; }
        if (recover_persistent_reasoning(request, published, decision.finish_reason)) {
            return true;
        }
        append_output(request, std::move(published), !decision.finished());
        if (decision.finished()) {
            finish_generation(request, decision.finish_reason, decision.stop_token_kind);
            return true;
        }
        return false;
    }

    void invalidate_lane_plans(std::uint32_t lane) noexcept { ++lane_plan_versions_[lane]; }

    static void suppress_token(ResolvedExecutionOptions& execution, TokenId token) {
        auto& count = execution.suppressed_token_count;
        if (count == execution.suppressed_token_ids.size()) {
            throw std::logic_error("output policy exceeds sampling exclusion capacity");
        }
        execution.suppressed_token_ids[count++] = token;
    }

    void configure_output_suppression(const OutputSession& output,
                                      ResolvedExecutionOptions& execution,
                                      bool suppress_model_stops) const {
        execution.suppressed_token_count = 0;
        if (suppress_model_stops) {
            for (const TokenId token : instance_.loaded->frontend.default_stop_policy().token_ids) {
                suppress_token(execution, token);
            }
        }
        if (const auto token = output.suppressed_reasoning_end_token()) {
            suppress_token(execution, *token);
        }
    }

    void enable_stop_suppression(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        if (request->stop_suppression_active) { return; }
        auto& execution = request->options.execution;
        configure_output_suppression(request->output, execution, true);
        instance_.program->set_suppressed_tokens_lane(
            lane, std::span<const TokenId>(execution.suppressed_token_ids)
                      .first(execution.suppressed_token_count));
        request->stop_suppression_active = true;
    }

    void synchronize_stop_suppression(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        auto& execution                  = request->options.execution;
        const auto previous_ids          = execution.suppressed_token_ids;
        const auto previous_count        = execution.suppressed_token_count;
        request->stop_suppression_active = !request->output.model_stop_tokens_allowed();
        configure_output_suppression(request->output, execution, request->stop_suppression_active);
        if (previous_count != execution.suppressed_token_count ||
            !std::equal(previous_ids.begin(), previous_ids.begin() + previous_count,
                        execution.suppressed_token_ids.begin())) {
            if (execution.suppressed_token_count == 0) {
                instance_.program->clear_suppressed_tokens_lane(lane);
            } else {
                instance_.program->set_suppressed_tokens_lane(
                    lane, std::span<const TokenId>(execution.suppressed_token_ids)
                              .first(execution.suppressed_token_count));
            }
        }
        instance_.program->set_typical_cycle_reasoning_lane(
            lane, generation_recovery_ && request->output.in_reasoning());
    }

    void remove_completed_slot(std::uint32_t lane) {
        // A cancelled recovery can hand an unchanged source back to retention. Preserve
        // its reclaim ticket so admission polls the same save before reusing the pages.
        if (!slots_[lane]->recovery_source_retained) { invalidate_lane_plans(lane); }
        slots_[lane].reset();
    }

    void consume_service_work(const std::shared_ptr<Request>& request, std::uint64_t work) {
        if (work == 0 || work > request->remaining_service_work) {
            throw std::logic_error("request service projection consumed " + std::to_string(work) +
                                   " quanta with " +
                                   std::to_string(request->remaining_service_work) + " remaining");
        }
        request->remaining_service_work -= work;
    }

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    void
    cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary) {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
            if (live_transfer_ && live_transfer_->request == request) { continue; }
            if (copy_hold_ && copy_hold_->lane == lane && !build_round_membership().empty()) {
                // Draining here would wait for the hold's in-flight disk reads and copies
                // while other lanes decode; the worker loop finishes it once they settle.
                if (!copy_hold_->cancel_pending) {
                    instance_.program->begin_copy_hold_cancel();
                    copy_hold_->cancel_pending = true;
                }
                continue;
            }
            cancel_lane(lane);
        }
    }

    [[nodiscard]] static bool has_settled_decode(const Request& request) noexcept {
        // A pre-close retry or a queued loop cut pauses decode without retiring the active
        // Program lane.
        return request.decode_ready || request.retry_before_forced_close ||
               request.loop_cut.has_value();
    }

    void cancel_lane(std::uint32_t lane) {
        const std::shared_ptr<Request> request = slots_[lane];
        if (copy_hold_ && copy_hold_->lane == lane) { drain_copy_hold_before_abort(); }
        if (request->recovery_source_retained) {
            complete_cancelled(request);
            return;
        }
        if (has_settled_decode(*request)) {
            if (!instance_.program->retain_reusable_lane(lane)) {
                instance_.program->abort_lane(lane);
            }
        } else if (!instance_.program->revert_cancelled_prefill_lane(lane)) {
            instance_.program->abort_lane(lane);
        }
        if (prefill_lane_ && *prefill_lane_ == lane) {
            instance_.request_memory.deactivate();
            prefill_lane_.reset();
        }
        complete_cancelled(request);
    }

    // At an orderly shutdown boundary every settled active request keeps its reusable state as
    // a retained lane, as a cancellation does, so shutdown_kv_tiers saves it before fail_all
    // aborts the lane. The lane of a drained copy hold (`held_lane`, kMaximumConcurrency for
    // none) and a live transfer's lane are not settled and are skipped.
    void retain_active_lanes_for_shutdown(std::uint32_t held_lane) noexcept {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || held_lane == lane || request->recovery_source_retained ||
                (live_transfer_ && live_transfer_->request == request)) {
                continue;
            }
            detail::run_secondary_cleanup([&] {
                if (has_settled_decode(*request)) {
                    (void)instance_.program->retain_reusable_lane(lane);
                } else {
                    (void)instance_.program->revert_cancelled_prefill_lane(lane);
                }
            });
        }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    account_left_pending(*it, now);
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (!(*it)->cache_fallback && now >= (*it)->deadline) {
                    account_left_pending(*it, now);
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
            published_waiting_requests_.store(static_cast<std::uint32_t>(pending_.size()),
                                              std::memory_order_relaxed);
        }
        if (protection_) {
            const auto removed_protected = [&](const std::shared_ptr<Request>& request) {
                return request->id == protection_->head_request_id;
            };
            if (std::any_of(cancelled.begin(), cancelled.end(), removed_protected) ||
                std::any_of(expired.begin(), expired.end(), removed_protected)) {
                protection_.reset();
            }
        }
        for (const auto& request : cancelled) { complete_cancelled(request); }
        for (const auto& request : expired) {
            complete_error(request, std::make_exception_ptr(RequestError(
                                        RequestErrorKind::QueueTimeout,
                                        "inference request expired while waiting for admission")));
        }
        return have_pending;
    }

    // Small remaining suffixes finish without ordinary decode yields or mixed-forward staging.
    [[nodiscard]] PrefillPace prefill_pace(std::uint32_t remaining_tokens) const noexcept {
        if (!shared_prefill_ || remaining_tokens < mixed_forward_min_tokens_) {
            return PrefillPace::Exclusive;
        }
        for (const auto& request : slots_) {
            if (request != nullptr && request->decode_ready) { return PrefillPace::Shared; }
        }
        return PrefillPace::Exclusive;
    }

    [[nodiscard]] RoundMembership build_round_membership() const {
        RoundMembership membership;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !request->decode_ready || request->growth_blocked) {
                continue;
            }
            if (!request->budget) {
                throw std::logic_error("decode-ready request has no generation budget");
            }
            membership.lanes[membership.size]   = lane;
            membership.budgets[membership.size] = request->budget->round_budget();
            if (chunked_execution_) {
                auto& budget = membership.budgets[membership.size];
                budget.generated_tokens_remaining =
                    std::min(budget.generated_tokens_remaining, window_remaining(*request));
                if (budget.generated_tokens_remaining == 0) { continue; }
            }
            ++membership.size;
        }
        return membership;
    }

    [[nodiscard]] static std::uint32_t window_consumed(const Request& request) noexcept {
        return request.budget ? request.window_budget_origin - request.budget->remaining() : 0;
    }

    [[nodiscard]] static std::uint32_t window_remaining(const Request& request) noexcept {
        const auto consumed = window_consumed(request);
        return request.window_output_tokens > consumed ? request.window_output_tokens - consumed
                                                       : 0;
    }

    [[nodiscard]] bool completion_fits(const std::shared_ptr<Request>& request,
                                       const Request* excluded = nullptr) const {
        std::uint64_t lanes   = request->completion_resources.active_lanes;
        std::uint64_t main    = request->completion_resources.main_kv_pages;
        std::uint64_t backend = request->completion_resources.backend_kv_pages;
        for (const auto& member : completion_cohort_) {
            if (member == request || member.get() == excluded) continue;
            lanes += member->completion_resources.active_lanes;
            main += member->completion_resources.main_kv_pages;
            backend += member->completion_resources.backend_kv_pages;
        }
        return lanes <= admission_capacity_.active_lanes &&
               main <= admission_capacity_.main_kv_pages &&
               backend <= admission_capacity_.backend_kv_pages;
    }

    bool claim_completion(const std::shared_ptr<Request>& request) {
        if (request->completion_member) return true;
        if (!completion_fits(request)) return false;
        completion_cohort_.push_back(request);
        request->completion_member = true;
        return true;
    }

    void release_completion_claim(const std::shared_ptr<Request>& request) {
        if (!request->completion_member) return;
        std::erase(completion_cohort_, request);
        request->completion_member = false;
    }

    void select_completion_cohort() {
        if (!chunked_execution_ || !suspended_.empty() || live_transfer_) return;
        auto ordered = slots_;
        std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
            if (!a) return false;
            if (!b) return true;
            return a->queue_order < b->queue_order;
        });
        for (const auto& request : ordered) {
            if (request && !request->completion_member && claim_completion(request)) {
                instance_.program->release_suspension_credit(request->id);
            }
        }
    }

    [[nodiscard]] KvPressureRequest pressure_snapshot(const Request& request) const {
        return {.id                = request.id,
                .queue_order       = request.queue_order,
                .resident          = request.lane.has_value(),
                .growth_blocked    = request.growth_blocked,
                .completion_member = request.completion_member,
                .suspend_ready     = (request.decode_ready || request.recovery_waiting_resources) &&
                                     !request.retry_before_forced_close &&
                                     (!live_transfer_ || live_transfer_->request->id != request.id),
                .useful_chunk_since_resume =
                    request.suspension_count == 0 ||
                    window_consumed(request) - request.resumed_at_output >= 8192};
    }

    [[nodiscard]] std::vector<KvPressureRequest> pressure_snapshot() const {
        std::vector<KvPressureRequest> requests;
        requests.reserve(max_concurrency_ + suspended_.size());
        for (const auto& request : slots_) {
            if (request) requests.push_back(pressure_snapshot(*request));
        }
        for (const auto& request : suspended_) requests.push_back(pressure_snapshot(*request));
        return requests;
    }

    // Outcome of funding a reservation on `lane` from free retained lanes.
    //   Fits:    the reservation fits now; any victims were saved and released.
    //   Pending: enough retained KV exists, but a victim's save is still in flight (its RAM
    //            copies or a direct disk write); the caller keeps its claim and retries at a
    //            later boundary while peers decode.
    //   Short:   releasing every eligible retained lane still cannot fund it.
    enum class RetainedReclaim : std::uint8_t { Fits, Pending, Short };

    // A parked copy-hold owns its fork source and, until it evicts them, its victims; another
    // transaction must neither capture nor release them.
    [[nodiscard]] bool held_by_copy_hold(std::uint32_t lane) const noexcept {
        if (!copy_hold_) return false;
        const CopyHold& hold = *copy_hold_;
        if (hold.fork_source == lane) return true;
        if (hold.victims_evicted) return false;
        const auto victims = std::span(hold.victim_lanes).first(hold.victim_count);
        return std::find(victims.begin(), victims.end(), lane) != victims.end();
    }

    // True when no admitted lane can run a decode round or a prefill step this boundary, so a
    // host wait for a retained lane's save stalls nothing.
    [[nodiscard]] bool nothing_else_runnable() const {
        return !prefill_lane_ && build_round_membership().empty();
    }

    // A settled capture attempt for this lane version. Zero means it completed without a
    // RAM entry; a nonzero ID must still be indexed or the source needs another save.
    [[nodiscard]] std::optional<std::uint64_t> reclaim_capture(std::uint32_t lane) const {
        const auto& capture = reclaim_captures_[lane];
        if (capture.version != lane_plan_versions_[lane] + 1 ||
            (capture.ram_id != 0 && !instance_.program->has_ram_entry(capture.ram_id))) {
            return std::nullopt;
        }
        return capture.ram_id;
    }

    // Funds `resources` on `lane` (its own reservation counts, and with `vacate` its retained
    // continuation too) by releasing only as many free retained lanes as it needs, cheapest
    // first (Program::retained_lane_precedes). Each victim is saved to the host tiers before its
    // pages are released, so a later turn restores it instead of recomputing it; a save the tiers
    // cannot store still releases the lane. Saves never block unless `may_block` (nothing else
    // can make progress): a victim whose save would wait for a disk write is passed over for
    // the next one, and released victims wait for their RAM copies at a later boundary. A
    // pending result keeps every saved victim retained and marked, so the retry neither saves
    // it twice nor loses it.
    [[nodiscard]] RetainedReclaim
    reclaim_retained_kv(std::uint32_t lane, const AdmissionResources& resources, bool vacate,
                        bool may_block,
                        std::optional<std::uint32_t> protected_lane = std::nullopt) {
        const auto eligible = [&](std::uint32_t other) {
            return other != lane && other != protected_lane && !slots_[other] &&
                   !held_by_copy_hold(other) && instance_.program->has_retained_lane(other);
        };
        std::array<std::uint32_t, kMaximumConcurrency> victims{};
        std::size_t count  = 0;
        const bool vacates = vacate && instance_.program->has_retained_lane(lane);
        if (vacates) victims[count++] = lane;
        // Prove the reservation can be funded at all before saving anything.
        {
            auto all       = victims;
            auto all_count = count;
            for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
                if (eligible(other)) all[all_count++] = other;
            }
            if (!instance_.program->kv_fits_after_releasing(lane, resources,
                                                            std::span(all).first(all_count)))
                return RetainedReclaim::Short;
        }
        std::array<std::uint64_t, kMaximumConcurrency> saved_ids{};
        std::size_t saved_count = 0;
        // Saves `victim` unless a reclaim already did; false when the store is deferred.
        const auto save = [&](std::uint32_t victim) {
            const auto existing  = reclaim_capture(victim);
            std::uint64_t ram_id = existing.value_or(0);
            if (!existing) {
                bool deferred = false;
                (void)instance_.program->capture_retained_lane(
                    victim, &ram_id, may_block, &deferred, std::span(saved_ids).first(saved_count));
                if (deferred) return false;
                reclaim_captures_[victim] = {.version = lane_plan_versions_[victim] + 1,
                                             .ram_id  = ram_id};
            }
            if (ram_id != 0) saved_ids[saved_count++] = ram_id;
            return true;
        };
        if (vacates && !save(lane)) return RetainedReclaim::Pending;
        std::array<bool, kMaximumConcurrency> passed{};
        while (!instance_.program->kv_fits_after_releasing(lane, resources,
                                                           std::span(victims).first(count))) {
            std::optional<std::uint32_t> victim;
            for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
                if (!eligible(other) || passed.at(other) ||
                    std::find(victims.begin(), victims.begin() + count, other) !=
                        victims.begin() + count)
                    continue;
                if (!victim || instance_.program->retained_lane_precedes(other, *victim))
                    victim = other;
            }
            // Every eligible lane together fits, so only passed-over saves can be missing.
            if (!victim) return RetainedReclaim::Pending;
            if (!save(*victim)) {
                passed.at(*victim) = true;
                continue;
            }
            victims[count++] = *victim;
        }
        if (count == 0) return RetainedReclaim::Fits;
        // The saves' page copies read the victims' pages before they are released.
        if (!instance_.program->kv_ram_copies_ready()) {
            if (!may_block) return RetainedReclaim::Pending;
            instance_.program->wait_kv_ram_copies();
        }
        for (const std::uint32_t victim : std::span(victims).first(count)) {
            instance_.program->evict_retained_lane(victim);
            invalidate_lane_plans(victim);
        }
        return RetainedReclaim::Fits;
    }

    struct RetryDestination {
        std::uint32_t lane;
        RetainedReclaim reclaim;
    };

    [[nodiscard]] std::optional<std::uint32_t>
    retry_spare_lane(std::optional<std::uint32_t> ancestor) const {
        std::optional<std::uint32_t> destination;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (lane == ancestor || slots_[lane] || held_by_copy_hold(lane)) { continue; }
            if (!instance_.program->has_retained_lane(lane)) { return lane; }
            if (!destination || instance_.program->retained_lane_precedes(lane, *destination)) {
                destination = lane;
            }
        }
        return destination;
    }

    void remember_retry_ancestor(Request& request, std::uint32_t source) const {
        if (instance_.program->retained_lane_cache_writable(source)) {
            request.retry_ancestor =
                typename Request::RetryAncestor{source, lane_plan_versions_[source]};
        }
    }

    [[nodiscard]] std::optional<std::uint32_t>
    protected_retry_ancestor(const Request& request) const {
        if (request.retry_ancestor &&
            request.retry_ancestor->version == lane_plan_versions_[request.retry_ancestor->lane]) {
            return request.retry_ancestor->lane;
        }
        return std::nullopt;
    }

    // The source still owns its executor slot, so ordinary victim selection cannot release it
    // while funding a different destination. If no spare lane can fit beside it, the ordinary
    // vacate path captures the complete original to RAM if it can, before reusing its slot.
    [[nodiscard]] RetryDestination fund_edited_tool_retry(std::uint32_t source,
                                                          const AdmissionResources& resources,
                                                          bool preserve_source,
                                                          std::optional<std::uint32_t> ancestor,
                                                          bool may_block) {
        if (preserve_source && instance_.program->retained_lane_cache_writable(source)) {
            if (const auto destination = retry_spare_lane(ancestor)) {
                const auto result =
                    reclaim_retained_kv(*destination, resources, true, may_block, ancestor);
                if (result != RetainedReclaim::Short) { return {*destination, result}; }
            }
        }
        return {source, reclaim_retained_kv(source, resources, true, may_block, ancestor)};
    }

    // Window growth is committed before decode membership is built. Live transfer plans hold
    // released capacity exclusively: peers may spend their existing windows, but cannot grow.
    void refresh_execution_windows() {
        if (!chunked_execution_ || live_transfer_ || !pressure_victims_.empty()) return;
        select_completion_cohort();
        if (growth_priority_ != 0 &&
            std::any_of(slots_.begin(), slots_.end(), [&](const auto& request) {
                return request && request->id == growth_priority_ &&
                       request->recovery_waiting_resources;
            }))
            return;
        bool changed = false;
        // Returns true while the grant waits for retained lanes' RAM captures to land.
        const auto grow = [&](const std::shared_ptr<Request>& request) {
            if (!request || !request->decode_ready || request->recovery_pending) return false;
            request->retained_reclaim_pending = false;
            const bool was_blocked            = request->growth_blocked;
            request->growth_blocked           = window_remaining(*request) == 0;
            changed                           = changed || was_blocked != request->growth_blocked;
            if (!request->growth_blocked) return false;
            const auto lane      = *request->lane;
            const auto consumed  = window_consumed(*request);
            const auto remaining = request->budget->remaining();
            for (auto grant = std::min<std::uint32_t>(8192, remaining); grant != 0; grant /= 2) {
                const auto window = instance_.program->plan_window(lane, consumed + grant);
                if (!post_release_fits(window.admission, request.get(), {})) continue;
                if (!request->completion_member && !instance_.program->reserve_suspension_credit(
                                                       request->id, window.suspension_bytes)) {
                    continue;
                }
                // Free retained lanes fund the window (reclaim_retained_kv). While their saves
                // land, this lane sits out and keeps its claim; peers keep decoding.
                bool granted = instance_.program->grant_window(lane, window);
                if (!granted) {
                    const auto reclaim =
                        reclaim_retained_kv(lane, window.admission, false, nothing_else_runnable());
                    if (reclaim == RetainedReclaim::Pending) {
                        request->retained_reclaim_pending = true;
                        if (!request->completion_member) {
                            (void)instance_.program->reserve_suspension_credit(
                                request->id, request->suspension_bytes);
                        }
                        return true;
                    }
                    // The accounting fits but retained lanes cannot free the pages. While a
                    // copy-hold keeps its victims and fork source mapped, the hold resolves it
                    // and the pressure plan must not take this lane as its recipient. Otherwise
                    // the pages are held by state the accounting does not model; a smaller grant
                    // is tried, and failing all, the lane stays an ordinary blocked lane that
                    // the pressure plan may fund by suspending newer residents.
                    if (reclaim == RetainedReclaim::Short) {
                        if (!copy_hold_) continue;
                        request->retained_reclaim_pending = true;
                    }
                    if (reclaim == RetainedReclaim::Fits)
                        granted = instance_.program->grant_window(lane, window);
                }
                if (granted) {
                    request->retained_reclaim_pending = false;
                    request->window_output_tokens     = window.output_tokens;
                    request->admission_resources      = window.admission;
                    request->suspension_bytes         = window.suspension_bytes;
                    request->growth_blocked           = false;
                    ++cumulative_stats_.kv_window_extensions;
                    changed = true;
                    return false;
                }
            }
            // No window was granted: return the credit to the held window. Besides this
            // attempt's own reservations, that releases the tentative growth credit of a
            // KV-pressure transaction that ends here without growth, such as one whose later
            // victim could not start its suspension.
            if (!request->completion_member) {
                (void)instance_.program->reserve_suspension_credit(request->id,
                                                                   request->suspension_bytes);
            }
            return false;
        };
        if (growth_priority_ != 0) {
            for (const auto& request : slots_) {
                // Capacity released for this recipient stays held until its captures land.
                if (request && request->id == growth_priority_ && grow(request)) {
                    if (changed) publish_runtime_stats();
                    return;
                }
            }
            growth_priority_ = 0;
        }
        // Protected members consume growth first; backed peers can evacuate into secured RAM.
        for (const auto& request : slots_) {
            if (request && request->completion_member) (void)grow(request);
        }
        for (const auto& request : slots_) {
            if (request && !request->completion_member) (void)grow(request);
        }
        // Stable decode rounds do not take the stats mutex. Publish only a window grant or
        // blocked-state transition, before the resulting decode membership can execute.
        if (changed) { publish_runtime_stats(); }
    }

    [[nodiscard]] static AdmissionResources current_entitlement(const Request& request) {
        auto held = request.admission_resources;
        if (request.pending_recovery_claim) {
            // A replacement shares its original entitlement until the capture settles.
            const auto& claim     = *request.pending_recovery_claim;
            held.main_kv_pages    = std::max(held.main_kv_pages, claim.main_kv_pages);
            held.backend_kv_pages = std::max(held.backend_kv_pages, claim.backend_kv_pages);
        }
        return held;
    }

    struct ResourceTotals {
        std::uint64_t main    = 0;
        std::uint64_t backend = 0;
        std::uint32_t lanes   = 0;
    };

    [[nodiscard]] ResourceTotals
    post_release_totals(const AdmissionResources& desired, const Request* replaced,
                        std::span<const std::shared_ptr<Request>> victims,
                        const Request* adjusted                      = nullptr,
                        const AdmissionResources* adjusted_resources = nullptr) const {
        ResourceTotals totals{desired.main_kv_pages, desired.backend_kv_pages,
                              desired.active_lanes};
        for (const auto& request : slots_) {
            if (!request || request.get() == replaced ||
                std::find(victims.begin(), victims.end(), request) != victims.end())
                continue;
            const auto held =
                request.get() == adjusted ? *adjusted_resources : current_entitlement(*request);
            totals.main += held.main_kv_pages;
            totals.backend += held.backend_kv_pages;
            ++totals.lanes;
        }
        return totals;
    }

    [[nodiscard]] bool
    post_release_fits(const AdmissionResources& desired, const Request* replaced,
                      std::span<const std::shared_ptr<Request>> victims,
                      const Request* adjusted                      = nullptr,
                      const AdmissionResources* adjusted_resources = nullptr) const {
        const auto totals =
            post_release_totals(desired, replaced, victims, adjusted, adjusted_resources);
        return totals.main <= admission_capacity_.main_kv_pages &&
               totals.backend <= admission_capacity_.backend_kv_pages &&
               totals.lanes <= admission_capacity_.active_lanes;
    }

    [[nodiscard]] bool ingress_entitlement_fits(const AdmissionResources& resources) const {
        return chunked_execution_ || post_release_fits(resources, nullptr, {});
    }

    // Probe answers whether shrinking residents' unused windows to their floors could fund the
    // transaction, without changing anything; Apply performs the shrink.
    enum class WindowReclaim : std::uint8_t { Probe, Apply };

    bool reclaim_unused_windows(const AdmissionResources& desired, const Request* replaced,
                                std::span<const std::shared_ptr<Request>> victims = {},
                                WindowReclaim mode = WindowReclaim::Apply) {
        if (post_release_fits(desired, replaced, victims)) return true;

        struct Donor {
            std::shared_ptr<Request> request;
            ExecutionWindow minimum;
            std::uint64_t slack = 0;
        };

        std::array<Donor, kMaximumConcurrency> donors;
        std::size_t count = 0;
        for (const auto& request : slots_) {
            if (!request || request.get() == replaced || !request->decode_ready ||
                request->recovery_pending || window_remaining(*request) <= 1 ||
                std::find(victims.begin(), victims.end(), request) != victims.end())
                continue;
            const auto minimum =
                instance_.program->plan_window(*request->lane, window_consumed(*request) + 1);
            const auto& current = request->admission_resources;
            if (minimum.admission.main_kv_pages > current.main_kv_pages ||
                minimum.admission.backend_kv_pages > current.backend_kv_pages) {
                throw std::logic_error("target shrink floor exceeds its current entitlement");
            }
            const auto slack = static_cast<std::uint64_t>(current.main_kv_pages -
                                                          minimum.admission.main_kv_pages) +
                               current.backend_kv_pages - minimum.admission.backend_kv_pages;
            if (slack != 0) donors[count++] = {request, minimum, slack};
        }
        // Shrink nothing unless every donor at its floor proves the whole transaction: a
        // partial reclaim would strip peers' windows without serving the requester.
        {
            const auto totals           = post_release_totals(desired, replaced, victims);
            std::uint64_t main_slack    = 0;
            std::uint64_t backend_slack = 0;
            for (std::size_t index = 0; index < count; ++index) {
                const auto& current = donors[index].request->admission_resources;
                const auto& floor   = donors[index].minimum.admission;
                main_slack += current.main_kv_pages - floor.main_kv_pages;
                backend_slack += current.backend_kv_pages - floor.backend_kv_pages;
            }
            if (totals.lanes > admission_capacity_.active_lanes ||
                totals.main > admission_capacity_.main_kv_pages + main_slack ||
                totals.backend > admission_capacity_.backend_kv_pages + backend_slack)
                return false;
            if (mode == WindowReclaim::Probe) return true;
        }
        const auto precedes = [](const auto& a, const auto& b) {
            if (a.slack != b.slack) return a.slack > b.slack;
            return a.request->queue_order > b.request->queue_order;
        };
        for (std::size_t i = 1; i < count; ++i) {
            for (auto at = i; at != 0 && precedes(donors[at], donors[at - 1]); --at) {
                std::swap(donors[at], donors[at - 1]);
            }
        }
        bool changed = false;
        for (std::size_t index = 0; index < count; ++index) {
            const auto& donor = donors[index].request;
            auto window       = donors[index].minimum;
            if (post_release_fits(desired, replaced, victims, donor.get(), &window.admission)) {
                // Keep the largest useful output end that satisfies this concrete transaction.
                // Physical rounding and speculative floors remain entirely target-owned.
                auto low  = window.output_tokens;
                auto high = donor->window_output_tokens - 1;
                while (low < high) {
                    const auto middle    = low + (high - low + 1) / 2;
                    const auto candidate = instance_.program->plan_window(*donor->lane, middle);
                    if (post_release_fits(desired, replaced, victims, donor.get(),
                                          &candidate.admission)) {
                        low = middle;
                    } else {
                        high = middle - 1;
                    }
                }
                window = instance_.program->plan_window(*donor->lane, low);
            }
            if (!instance_.program->shrink_window(*donor->lane, window)) continue;
            donor->window_output_tokens = window.output_tokens;
            donor->admission_resources  = window.admission;
            donor->suspension_bytes     = window.suspension_bytes;
            if (!donor->completion_member &&
                !instance_.program->reserve_suspension_credit(donor->id, window.suspension_bytes)) {
                throw std::logic_error("resident window shrink lost its secured RAM credit");
            }
            changed = true;
            if (post_release_fits(desired, replaced, victims)) break;
        }
        if (changed) publish_runtime_stats();
        return post_release_fits(desired, replaced, victims);
    }

    bool begin_live_suspension(const std::shared_ptr<Request>& request) {
        if (!request->lane || slots_[*request->lane] != request ||
            request->cancelled.load(std::memory_order_acquire) || request->completion_member ||
            (!request->decode_ready && !request->recovery_waiting_resources))
            return false;
        const auto lane = *request->lane;
        if (!instance_.program->start_suspend(lane, request->id)) return false;
        request->suspended_timings     = instance_.program->generation_timings_lane(lane);
        request->suspended_speculative = instance_.program->speculative_stats_lane(lane);
        request->suspended_captured_checkpoint =
            instance_.program->captured_context_checkpoint_tokens_lane(lane);
        request->suspended_restored_checkpoint =
            instance_.program->restored_context_checkpoint_tokens_lane(lane);
        live_transfer_.emplace(LiveTransfer{request, lane, false, {}});
        request->decode_ready = false;
        signal_control();
        return true;
    }

    bool advance_live_transfer() {
        if (!live_transfer_) return false;
        const auto transfer = *live_transfer_;
        const auto request  = transfer.request;
        const bool ready    = transfer.restoring ? instance_.program->resume_ready(request->id)
                                                 : instance_.program->suspension_ready(request->id);
        if (!ready) return false;
        harvest_kv_copy_seconds(request);
        if (transfer.restoring) {
            instance_.program->finish_resume(transfer.lane, request->id);
            if (request->completion_member)
                instance_.program->release_suspension_credit(request->id);
            request->window_output_tokens = transfer.window.output_tokens;
            request->admission_resources  = transfer.window.admission;
            request->suspension_bytes     = transfer.window.suspension_bytes;
            request->resumed_at_output    = window_consumed(*request);
            request->growth_blocked       = request->recovery_waiting_resources;
            request->decode_ready         = !request->recovery_pending;
            ++cumulative_stats_.kv_live_resumes;
        } else {
            instance_.program->finish_suspend(transfer.lane, request->id);
            slots_[transfer.lane].reset();
            invalidate_lane_plans(transfer.lane);
            request->lane.reset();
            ++request->suspension_count;
            ++cumulative_stats_.kv_live_suspensions;
            suspended_.push_back(request);
        }
        live_transfer_.reset();
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (request->lane) {
                cancel_lane(*request->lane);
            } else {
                complete_cancelled(request);
            }
        }
        publish_runtime_stats();
        return true;
    }

    bool try_resume_live_request() {
        if (suspended_.empty() || live_transfer_ || copy_hold_ || prefill_lane_) return false;
        const auto position = std::min_element(
            suspended_.begin(), suspended_.end(),
            [](const auto& a, const auto& b) { return a->queue_order < b->queue_order; });
        // Keep ownership after the deque element is erased at resume commit.
        // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
        const auto request = *position;
        if (request->cancelled.load(std::memory_order_acquire)) {
            complete_cancelled(request);
            return true;
        }
        const auto consumed     = window_consumed(*request);
        const bool joins_cohort = completion_fits(request);
        for (auto grant = std::min<std::uint32_t>(8192, request->budget->remaining()); grant != 0;
             grant /= 2) {
            const auto desired = request->recovery_pending
                                     ? request->window_output_tokens
                                     : std::max(request->window_output_tokens, consumed + grant);
            const auto window  = instance_.program->plan_suspended_window(request->id, desired);
            // Beside other residents, a resume must also leave room for its next growth grant,
            // up to its lifetime output, or that grant suspends it again at once. When no
            // resident can decode or start a queued retry, the margin would only stall the
            // worker, so the resume then needs just its window. A retry still waiting on its
            // own resources only starts once it fits and needs no new RAM credit.
            const auto retry_startable = [&](const std::shared_ptr<Request>& queued) {
                return queued->lane &&
                       (!queued->recovery_waiting_resources ||
                        (queued->completion_member &&
                         post_release_fits(queued->recovery_window.admission, queued.get(), {})));
            };
            const bool others_resident =
                std::any_of(slots_.begin(), slots_.begin() + max_concurrency_,
                            [](const auto& slot) { return slot != nullptr; }) &&
                (!kv_pressure_.no_executable_work() ||
                 std::any_of(recovery_queue_.begin(), recovery_queue_.end(), retry_startable));
            const std::uint32_t headroom_end =
                std::max(desired, std::min(desired + kResumeMarginTokens,
                                           consumed + request->budget->remaining()));
            const auto required =
                others_resident
                    ? instance_.program->plan_suspended_window(request->id, headroom_end).admission
                    : window.admission;
            if (!post_release_fits(required, nullptr, {})) continue;
            if (!joins_cohort &&
                !instance_.program->reserve_suspension_credit(request->id, window.suspension_bytes))
                continue;
            std::optional<std::uint32_t> target;
            std::optional<std::uint32_t> empty;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                // Prefer a free lane the window fits without releasing anything, then the
                // cheapest retained lane, which the resume vacates.
                if (slots_[lane] || held_by_copy_hold(lane)) continue;
                if (!instance_.program->has_retained_lane(lane)) {
                    if (instance_.program->kv_fits_after_releasing(lane, window.admission, {})) {
                        target = lane;
                        break;
                    }
                    if (!empty) empty = lane;
                } else if (!target || instance_.program->retained_lane_precedes(lane, *target)) {
                    target = lane;
                }
            }
            if (!target) target = empty;
            if (!target) return false;
            const auto lane = *target;
            const auto reclaim =
                reclaim_retained_kv(lane, window.admission, true, nothing_else_runnable());
            if (reclaim == RetainedReclaim::Pending) return false;
            if (reclaim == RetainedReclaim::Short) continue;
            const bool claimed = joins_cohort && !request->completion_member;
            if (claimed && !claim_completion(request)) continue;
            if (!instance_.program->start_resume(lane, request->id, window)) {
                if (claimed) release_completion_claim(request);
                continue;
            }
            suspended_.erase(position);
            request->lane = lane;
            slots_[lane]  = request;
            invalidate_lane_plans(lane);
            live_transfer_.emplace(LiveTransfer{request, lane, true, window});
            return true;
        }
        return false;
    }

    AdmissionProgress try_admit_windowed() {
        if (growth_priority_ != 0) return AdmissionProgress::None;
        const auto admitted = pressure_snapshot();
        if (!kv_pressure_.allows_ingress(admitted)) return AdmissionProgress::None;
        const auto queued = pending_snapshot();
        if (!queued.empty() && window_head_id_ != queued.front()->id) {
            window_head_id_     = queued.front()->id;
            window_head_bypass_ = max_concurrency_ - 1;
        }
        for (const auto& request : queued) {
            if (request->id != window_head_id_ && window_head_bypass_ == 0) break;
            try {
                ensure_base_plan(request);
                if (!admission_resources_fit(request->completion_resources, admission_capacity_)) {
                    (void)remove_pending_error(
                        request, std::make_exception_ptr(
                                     RequestError(RequestErrorKind::ContextLengthExceeded,
                                                  "request exceeds Engine exclusive KV capacity")));
                    return AdmissionProgress::ControlProgress;
                }
                const bool joins_cohort = completion_fits(request);
                auto choice             = find_admission_lane(request);
                if (!choice &&
                    std::any_of(slots_.begin(), slots_.begin() + max_concurrency_,
                                [](const auto& slot) { return !slot; }) &&
                    (joins_cohort ||
                     instance_.program->reserve_suspension_credit(
                         request->id, request->base_plan->summary().suspension_bytes))) {
                    (void)reclaim_unused_windows(request->base_plan->summary().admission, nullptr);
                    choice = find_admission_lane(request);
                }
                bool funded = false;
                for (;;) {
                    if (choice) {
                        const Plan& selected_plan =
                            choice->ram_entry_id != 0 ? request->ram_plan.value()
                            : choice->disk_entry_id != 0
                                ? request->disk_plan.value()
                                : request->lane_plans[choice->fork_source.value_or(choice->lane)]
                                      .value();
                        // Imported checkpoint heads can make the winning image larger than
                        // the cold base plan. Search window sizes against both GPU and RAM.
                        const auto image_bytes = selected_plan.summary().suspension_bytes;
                        const auto ram_version = instance_.program->kv_ram_index_version();
                        funded = joins_cohort || instance_.program->reserve_suspension_credit(
                                                     request->id, image_bytes);
                        // Live credit takes precedence over optional prefixes and can evict
                        // this unclaimed winner even when allocation fails. Reselect and fund
                        // its actual image at the same window before admitting or shrinking.
                        if (instance_.program->kv_ram_index_version() != ram_version) {
                            choice = find_admission_lane(request);
                            funded = false;
                            continue;
                        }
                        if (funded) break;
                    }
                    const auto previous = request->base_plan->summary().window_output_tokens;
                    if (previous <= 1) break;
                    request->options.execution.reservation_window_tokens =
                        std::max(1U, previous / 2);
                    release_planning_state(request);
                    ensure_base_plan(request);
                    choice = find_admission_lane(request);
                }
                if (!funded || !choice) {
                    // An unsuccessful probe must not pin live-image capacity.
                    instance_.program->release_suspension_credit(request->id);
                    continue;
                }
                if (joins_cohort) {
                    if (!claim_completion(request)) {
                        throw std::logic_error("completion cohort changed during admission claim");
                    }
                    // A reclaim probe may have secured credit; a member needs no own image.
                    instance_.program->release_suspension_credit(request->id);
                }
                const auto progress =
                    admit_planned_request(request, *choice, BackfillClass::None, 0);
                // A finalization token may immediately complete the request and release its
                // lane; it still counts as admitted.
                const bool was_admitted = request->budget.has_value() ||
                                          request->begin.has_value() ||
                                          (copy_hold_ && copy_hold_->request == request);
                if (was_admitted) {
                    if (request->id != window_head_id_ && window_head_bypass_ != 0)
                        --window_head_bypass_;
                } else {
                    instance_.program->release_suspension_credit(request->id);
                    release_completion_claim(request);
                }
                return progress;
            } catch (...) {
                // Shared device/state failure belongs to fail_all, including its transfer
                // fences. Do not disguise it as one rejected queued request.
                const auto error = std::current_exception();
                if (!is_request_local_error(error)) throw;
                instance_.program->release_suspension_credit(request->id);
                release_completion_claim(request);
                (void)remove_pending_error(request, error);
                return AdmissionProgress::ControlProgress;
            }
        }
        return AdmissionProgress::None;
    }

    bool plan_kv_pressure() {
        if (!chunked_execution_ || live_transfer_ || copy_hold_ || prefill_lane_) return false;
        while (!pressure_victims_.empty()) {
            // A cancelled recipient or a peer completion can make the remaining captures
            // unnecessary; drop them and re-plan from the current residents.
            const auto recipient =
                std::find_if(slots_.begin(), slots_.end(), [&](const auto& request) {
                    return request && request->id == growth_priority_;
                });
            if (growth_priority_ == 0 || recipient == slots_.end() ||
                post_release_fits(pressure_growth_, recipient->get(), {})) {
                pressure_victims_.clear();
                break;
            }
            const auto victim = pressure_victims_.front();
            pressure_victims_.pop_front();
            if (begin_live_suspension(victim)) return true;
        }
        // Capacity already released for a recipient stays with it while its captures land.
        if (growth_priority_ != 0 &&
            std::any_of(slots_.begin(), slots_.end(), [&](const auto& request) {
                return request && request->id == growth_priority_ &&
                       request->retained_reclaim_pending;
            }))
            return false;
        kv_pressure_.observe(pressure_snapshot(), !build_round_membership().empty());
        if (!kv_pressure_.pressure_needed()) return false;
        std::vector<KvPressureRequest> resident;
        std::vector<std::shared_ptr<Request>> requests;
        for (const auto& request : slots_) {
            if (request) {
                resident.push_back(pressure_snapshot(*request));
                requests.push_back(request);
            }
        }
        // A blocked completion member grows first; otherwise the oldest blocked resident.
        std::size_t recipient_index = requests.size();
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto& request = requests[i];
            // A grant waiting for retained lanes' RAM copies already fits; peers keep decoding.
            if (!request->growth_blocked || request->retained_reclaim_pending) continue;
            if (recipient_index == requests.size()) {
                recipient_index = i;
                continue;
            }
            const auto& chosen = requests[recipient_index];
            if (request->completion_member != chosen->completion_member
                    ? request->completion_member
                    : request->queue_order < chosen->queue_order)
                recipient_index = i;
        }
        if (recipient_index == requests.size()) return false;
        const auto recipient      = requests[recipient_index];
        auto growth               = recipient->recovery_waiting_resources
                                        ? recipient->recovery_window
                                        : instance_.program->plan_window(
                                              *recipient->lane,
                                              window_consumed(*recipient) +
                                                  std::min<std::uint32_t>(8192, recipient->budget->remaining()));
        AdmissionResources needed = growth.admission;
        const auto ranked         = kv_pressure_.ranked_victims(resident, recipient_index);
        {
            // Securing the recipient's larger RAM credit can evict optional RAM entries. Do it
            // only when donors or every eligible victim could fund at least its smallest grant.
            const auto smallest =
                recipient->recovery_waiting_resources
                    ? recipient->recovery_window.admission
                    : instance_.program
                          ->plan_window(*recipient->lane, window_consumed(*recipient) + 1)
                          .admission;
            std::vector<std::shared_ptr<Request>> everyone;
            everyone.reserve(ranked.size());
            for (const std::size_t index : ranked) everyone.push_back(requests[index]);
            if (!post_release_fits(smallest, recipient.get(), everyone) &&
                !reclaim_unused_windows(smallest, recipient.get(), {}, WindowReclaim::Probe))
                return false;
        }
        if (!recipient->completion_member &&
            !instance_.program->reserve_suspension_credit(recipient->id, growth.suspension_bytes)) {
            bool funded = false;
            if (!recipient->recovery_waiting_resources) {
                for (auto grant = std::min<std::uint32_t>(8192, recipient->budget->remaining()) / 2;
                     grant != 0; grant /= 2) {
                    growth = instance_.program->plan_window(*recipient->lane,
                                                            window_consumed(*recipient) + grant);
                    if (instance_.program->reserve_suspension_credit(recipient->id,
                                                                     growth.suspension_bytes)) {
                        needed = growth.admission;
                        funded = true;
                        break;
                    }
                }
            }
            if (!funded) return false;
        }

        if (reclaim_unused_windows(needed, recipient.get())) {
            growth_priority_ = recipient->id;
            return true;
        }
        // Suspend the shortest latest-first prefix whose release fits the growth, preferring a
        // smaller useful grant to another capture. Captures run one at a time; the released
        // capacity stays held for this recipient until the last capture completes.
        std::vector<std::shared_ptr<Request>> victims;
        for (const std::size_t index : ranked) {
            victims.push_back(requests[index]);
            bool fits = post_release_fits(needed, recipient.get(), victims);
            if (!fits && !recipient->recovery_waiting_resources) {
                for (auto grant = std::min<std::uint32_t>(8192, recipient->budget->remaining()) / 2;
                     grant != 0; grant /= 2) {
                    const auto smaller = instance_.program->plan_window(
                        *recipient->lane, window_consumed(*recipient) + grant);
                    if (!post_release_fits(smaller.admission, recipient.get(), victims)) continue;
                    if (!recipient->completion_member &&
                        !instance_.program->reserve_suspension_credit(recipient->id,
                                                                      smaller.suspension_bytes))
                        continue;
                    needed = smaller.admission;
                    fits   = true;
                    break;
                }
            }
            if (!fits) continue;
            pressure_victims_.assign(victims.begin() + 1, victims.end());
            pressure_growth_ = needed;
            growth_priority_ = recipient->id;
            if (begin_live_suspension(victims.front())) return true;
            pressure_victims_.clear();
            growth_priority_ = 0;
            break;
        }
        if (!recipient->completion_member) {
            (void)instance_.program->reserve_suspension_credit(recipient->id,
                                                               recipient->suspension_bytes);
        }
        return false;
    }

    [[nodiscard]] ActiveAdmissionSet active_admission_set() const {
        ActiveAdmissionSet active;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr) { continue; }
            if (request->admission_resources.active_lanes == 0 ||
                request->remaining_service_work == 0) {
                throw std::logic_error("active request has no admission accounting");
            }
            active.requests[active.size++] = ActiveAdmissionSnapshot{
                .request_id            = request->id,
                .resources             = current_entitlement(*request),
                .remaining_work_quanta = request->remaining_service_work,
                .backfill_epoch        = request->backfill_epoch,
                .backfill_class        = request->backfill_class,
            };
        }
        return active;
    }

    [[nodiscard]] bool
    recovery_preserves_admission_frontier(const Request& replaced,
                                          const AdmissionResources& resources) const {
        if (!protection_) { return true; }
        auto active = active_admission_set();
        for (auto& entry : std::span(active.requests).first(active.size)) {
            if (entry.request_id == replaced.id) { entry.resources = resources; }
        }
        // Keep the donor set and temporal classifications frozen. The shadow ledger substitutes
        // the retry's footprint for its existing claim, regardless of its physical destination.
        return persistent_backfill_is_safe(*protection_, active.span(), {}, admission_capacity_);
    }

    [[nodiscard]] bool resolve_prefill_step(const std::shared_ptr<Request>& request,
                                            const PrefillStepResult& step,
                                            bool cancel_at_boundary) {
        cumulative_stats_.computed_prefill_tokens += step.processed_prompt_tokens;
        if (replaced_prompt(*request)) {
            request->recovery.prefill_tokens += step.processed_prompt_tokens;
        }
        publish_hot_runtime_counters();
        consume_service_work(request, 1);
        if (step.host_input_consumed || step.complete) { request->host_input.reset(); }
        if (cancel_at_boundary) {
            if (!request->lane) { throw std::logic_error("cancelled prefill has no request lane"); }
            const std::uint32_t lane = *request->lane;
            if (prefill_lane_ && lane == *prefill_lane_) {
                instance_.request_memory.deactivate();
                prefill_lane_.reset();
            }
            if constexpr (requires(Program& program) { program.cancel_prefill_lane(lane); }) {
                instance_.program->cancel_prefill_lane(lane);
            } else if (step.complete) {
                instance_.program->resolve_prefill_lane(lane, true);
            } else if (!instance_.program->revert_cancelled_prefill_lane(lane)) {
                instance_.program->abort_lane(lane);
            }
            complete_cancelled(request);
            return true;
        }
        if (!step.complete) {
            if (!suspended_prefill_lane_) { prefill_interruptible_ = true; }
            return false;
        }
        if (!request->lane) { throw std::logic_error("completed prefill has no request lane"); }
        if (prefill_lane_ && *request->lane == *prefill_lane_) {
            instance_.request_memory.deactivate();
            prefill_lane_.reset();
        }
        if (!replaced_prompt(*request)) {
            request->begin = step.summary;
        } else {
            ++request->recovery.prefill_samples;
            publish_recovery(request, RecoveryEventKind::RetryPrefillComplete,
                             request->replacement_cause);
        }
        if (step.round.tokens.size() != 1) {
            throw std::logic_error("prefill did not license exactly one token");
        }
        if (!resolve_prefill_sample(request, step.round)) { request->decode_ready = true; }
        return true;
    }

    void run_prefill_step() {
        if (!prefill_lane_) { throw std::logic_error("no request owns staged prefill"); }
        const std::uint32_t lane = *prefill_lane_;
        const auto request       = slots_[lane];
        if (request == nullptr || request->decode_ready) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        const auto started = Clock::now();
        PrefillStepResult step;
        try {
            step = instance_.program->advance_prefill_lane(
                lane, prefill_pace(instance_.program->prefill_remaining_tokens(lane)));
        } catch (...) {
            // A request-local failure (e.g. an output constraint with no eligible first token)
            // ends this request alone; anything else fails the Engine.
            if (!fail_admitted_request(request, lane, std::current_exception())) { throw; }
            publish_runtime_stats();
            return;
        }
        if (replaced_prompt(*request)) {
            request->recovery.prefill_seconds +=
                std::chrono::duration<double>(Clock::now() - started).count();
        }
        const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
        if (resolve_prefill_step(request, step, cancel_at_boundary)) { publish_runtime_stats(); }
    }

    [[nodiscard]] std::vector<std::shared_ptr<Request>> pending_snapshot() const {
        std::lock_guard lock(queue_mutex_);
        return {pending_.begin(), pending_.end()};
    }

    void account_left_pending(const std::shared_ptr<Request>& request,
                              Clock::time_point now) noexcept {
        request->queued_seconds +=
            std::chrono::duration<double>(now - request->pending_since).count();
        request->pending_since = now;
    }

    void begin_copy_hold(const std::shared_ptr<Request>& request) noexcept {
        if (!request->copy_hold_started) { request->copy_hold_started = Clock::now(); }
    }

    void end_copy_hold(const std::shared_ptr<Request>& request) noexcept {
        if (!request || !request->copy_hold_started) { return; }
        request->copy_hold_seconds +=
            std::chrono::duration<double>(Clock::now() - *request->copy_hold_started).count();
        request->copy_hold_started.reset();
    }

    // Engine errors that end an admitted request carry its recovery totals to the caller.
    [[nodiscard]] static std::exception_ptr
    attach_request_stats(std::exception_ptr error, const GenerationRecoveryStats& stats,
                         ReasoningLimitStats reasoning_limit) {
        if (!error) { return error; }
        try {
            std::rethrow_exception(error);
        } catch (const RequestError& request_error) {
            RequestError enriched(request_error.kind(), request_error.what(), stats);
            enriched.set_reasoning_limit(std::move(reasoning_limit));
            return std::make_exception_ptr(std::move(enriched));
        } catch (...) { return error; }
    }

    [[nodiscard]] bool erase_pending(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        const auto it = std::find(pending_.begin(), pending_.end(), request);
        if (it == pending_.end()) { return false; }
        pending_.erase(it);
        account_left_pending(request, Clock::now());
        published_waiting_requests_.store(static_cast<std::uint32_t>(pending_.size()),
                                          std::memory_order_relaxed);
        return true;
    }

    void clear_protection_if_head(const std::shared_ptr<Request>& request) noexcept {
        if (protection_ && protection_->head_request_id == request->id) { protection_.reset(); }
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            request->base_plan.emplace(
                instance_.program->plan_request_base(request->prompt, request->options.execution));
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (summary.admission.active_lanes != 1 || summary.service_work_quanta == 0) {
            throw std::logic_error("target request plan has invalid admission accounting");
        }
    }

    void ensure_lane_plan(const std::shared_ptr<Request>& request, std::uint32_t lane) {
        if (slots_[lane] != nullptr) { return; }
        if (request->lane_plan_versions[lane] == lane_plan_versions_[lane] &&
            request->lane_plans[lane]) {
            return;
        }
        request->lane_plans[lane].reset();
        request->lane_plans[lane].emplace(
            instance_.program->plan_request_for_lane(lane, request->prompt, *request->base_plan));
        request->lane_plan_versions[lane] = lane_plan_versions_[lane];
    }

    // Host-tier prefix lookup is optional: when planning it runs out of host memory, the request
    // keeps lane and cold admission instead of failing. Other planning errors propagate.
    template <class Lookup>
    [[nodiscard]] static std::optional<Plan> optional_host_reuse_plan(Lookup&& lookup) {
        try {
            return std::optional<Plan>(std::forward<Lookup>(lookup)());
        } catch (const std::bad_alloc&) { return std::nullopt; }
    }

    void ensure_ram_candidate(const std::shared_ptr<Request>& request) {
        if (!request->options.execution.allow_prefix_reuse) {
            request->ram_plan.reset();
            return;
        }
        const std::uint64_t version = instance_.program->kv_ram_index_version();
        if (request->ram_index_version == version) { return; }
        request->ram_plan.reset();
        // Recording the index version even when the lookup ran out of host memory keeps
        // allocation pressure from re-planning the same index every scheduler pass.
        std::optional<Plan> plan = optional_host_reuse_plan([&] {
            return instance_.program->plan_ram_reuse(request->prompt, *request->base_plan);
        });
        if (plan && plan->summary().reusable_prompt_tokens > 0 &&
            plan->summary().ram_entry_id != 0 &&
            plan->summary().reuse_source == PrefixReuseSource::HostRam) {
            request->ram_plan = std::move(plan);
        }
        request->ram_index_version = version;
    }

    void ensure_disk_candidate(const std::shared_ptr<Request>& request) {
        if (!request->options.execution.allow_prefix_reuse) {
            request->disk_plan.reset();
            return;
        }
        const std::uint64_t version = instance_.program->kv_disk_index_version();
        if (request->disk_index_version == version) { return; }
        request->disk_plan.reset();
        // Recording the index version even when the lookup ran out of host memory keeps
        // allocation pressure from re-planning the same index every scheduler pass.
        std::optional<Plan> plan = optional_host_reuse_plan([&] {
            return instance_.program->plan_disk_reuse(request->prompt, *request->base_plan);
        });
        if (plan && plan->summary().reusable_prompt_tokens > 0 &&
            plan->summary().disk_entry_id != 0 &&
            plan->summary().reuse_source == PrefixReuseSource::HostDisk) {
            request->disk_plan = std::move(plan);
        }
        request->disk_index_version = version;
    }

    [[nodiscard]] std::optional<LaneChoice>
    find_fork_lane(const std::shared_ptr<Request>& request) {
        std::array<std::uint8_t, kMaximumConcurrency> protected_lanes{};
        bool any_active = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane]) {
                any_active = true;
                continue;
            }
            ensure_lane_plan(request, lane);
            if (request->preservation_ram_versions[lane] !=
                    instance_.program->kv_ram_index_version() ||
                request->preservation_lane_versions[lane] != lane_plan_versions_[lane]) {
                request->preservation_unavailable[lane] = false;
            }
            protected_lanes[lane] =
                request->lane_plans[lane].value().summary().reusable_prompt_tokens != 0;
        }
        ensure_ram_candidate(request);
        ensure_disk_candidate(request);
        std::optional<LaneChoice> selected;
        std::uint32_t selected_reuse = 0;
        unsigned selected_rank       = 0;
        auto consider                = [&](LaneChoice choice, const Plan& plan, unsigned rank) {
            if (choice.fork_source) { choice.protected_lanes[*choice.fork_source] = 1; }
            std::array<std::uint32_t, kMaximumConcurrency> victims{};
            std::size_t count = 0;
            for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
                if (other != choice.lane && !slots_[other] && !choice.protected_lanes[other] &&
                    instance_.program->has_retained_lane(other)) {
                    victims[count++] = other;
                }
            }
            if (!instance_.program->can_admit_lane_after_releasing(
                    choice.lane, plan, std::span(victims).first(count))) {
                return;
            }
            choice.evict_retained = !instance_.program->can_admit_lane(choice.lane, plan);
            const auto reuse      = plan.summary().reusable_prompt_tokens;
            if (selected) {
                if (reuse < selected_reuse || (reuse == selected_reuse && rank > selected_rank)) {
                    return;
                }
                if (reuse == selected_reuse && rank == selected_rank) {
                    const bool dirty = instance_.program->has_retained_lane(choice.lane);
                    const bool selected_dirty =
                        instance_.program->has_retained_lane(selected->lane);
                    if (dirty && !selected_dirty) { return; }
                    if (dirty == selected_dirty &&
                        !instance_.program->retained_lane_precedes(choice.lane, selected->lane)) {
                        return;
                    }
                }
            }
            selected       = choice;
            selected_reuse = reuse;
            selected_rank  = rank;
        };
        for (std::uint32_t source = 0; source < max_concurrency_; ++source) {
            if (!protected_lanes[source]) { continue; }
            const Plan& plan = request->lane_plans[source].value();
            for (std::uint32_t destination = 0; destination < max_concurrency_; ++destination) {
                if (slots_[destination] || destination == source) { continue; }
                consider(LaneChoice{.lane = destination, .fork_source = source}, plan, 0);
            }
            if (!request->preservation_unavailable[source] &&
                instance_.program->retained_lane_cache_writable(source)) {
                consider(LaneChoice{.lane = source, .fork_source = source, .preserve_source = true},
                         plan, 3);
            }
        }
        for (std::uint32_t destination = 0; destination < max_concurrency_; ++destination) {
            if (slots_[destination]) { continue; }
            if (request->ram_plan) {
                consider(LaneChoice{.lane         = destination,
                                    .ram_entry_id = request->ram_plan->summary().ram_entry_id},
                         *request->ram_plan, 1);
            }
            if (request->disk_plan) {
                consider(LaneChoice{.lane          = destination,
                                    .disk_entry_id = request->disk_plan->summary().disk_entry_id},
                         *request->disk_plan, 2);
            }
            if (!protected_lanes[destination]) {
                consider(LaneChoice{.lane = destination, .protected_lanes = protected_lanes},
                         request->lane_plans[destination].value(), 4);
            }
        }
        if (!selected && !any_active) {
            throw RequestError(RequestErrorKind::Overloaded,
                               "preserving the cached source requires another lane or sufficient "
                               "RAM cache capacity");
        }
        return selected;
    }

    [[nodiscard]] std::optional<LaneChoice>
    find_admission_lane(const std::shared_ptr<Request>& request) {
        if (!request->options.execution.cache_write) { return find_fork_lane(request); }
        // Every plan of a request carries its base plan's KV entitlements, so lane feasibility
        // does not depend on the reuse source. Plan the optional host tiers only when some free
        // lane can take the request at all.
        bool lane_feasible = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_ && !lane_feasible; ++lane) {
            if (slots_[lane] != nullptr) { continue; }
            ensure_lane_plan(request, lane);
            const Plan& plan = request->lane_plans[lane].value();
            lane_feasible = instance_.program->can_admit_lane(lane, plan) ||
                            instance_.program->can_admit_lane_after_retained_eviction(lane, plan);
        }
        if (!lane_feasible) { return std::nullopt; }
        ensure_ram_candidate(request);
        ensure_disk_candidate(request);
        const Plan* ram_plan = request->ram_plan ? &*request->ram_plan : nullptr;
        const std::uint32_t ram_reuse =
            ram_plan != nullptr ? ram_plan->summary().reusable_prompt_tokens : 0U;
        const std::uint64_t ram_entry_id =
            ram_plan != nullptr ? ram_plan->summary().ram_entry_id : 0ULL;
        const Plan* disk_plan = request->disk_plan ? &*request->disk_plan : nullptr;
        const std::uint32_t disk_reuse =
            disk_plan != nullptr ? disk_plan->summary().reusable_prompt_tokens : 0U;
        const std::uint64_t disk_entry_id =
            disk_plan != nullptr ? disk_plan->summary().disk_entry_id : 0ULL;

        auto first_host_lane = [&](const Plan& host_plan,
                                   bool after_eviction) -> std::optional<std::uint32_t> {
            std::optional<std::uint32_t> dirty;

            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) { continue; }
                const bool feasible =
                    after_eviction
                        ? instance_.program->can_admit_lane_after_retained_eviction(lane, host_plan)
                        : instance_.program->can_admit_lane(lane, host_plan);
                if (!feasible) { continue; }
                if (!instance_.program->has_retained_lane(lane)) { return lane; }
                if (!dirty || instance_.program->retained_lane_precedes(lane, *dirty)) {
                    dirty = lane;
                }
            }
            return dirty;
        };

        std::optional<LaneChoice> selected;
        std::uint32_t selected_reuse = 0;
        bool selected_dirty          = false;
        auto consider_vram           = [&](std::uint32_t lane, std::uint32_t reuse, bool evict) {
            const bool dirty = instance_.program->has_retained_lane(lane);
            if (selected && reuse < selected_reuse) { return; }
            if (selected && reuse == selected_reuse) {
                if (!selected_dirty) { return; }
                if (dirty) {
                    if (!instance_.program->retained_lane_precedes(lane, selected->lane)) {
                        return;
                    }
                }
            }
            selected = LaneChoice{
                .lane = lane, .evict_retained = evict, .ram_entry_id = 0, .disk_entry_id = 0};
            selected_reuse = reuse;
            selected_dirty = dirty;
        };
        auto consider_host = [&](std::uint32_t reuse, std::uint64_t ram_id, std::uint64_t disk_id,
                                 std::optional<std::uint32_t> lane, bool evict) {
            if (!lane || reuse == 0) { return; }
            if (selected && reuse <= selected_reuse) { return; }
            selected       = LaneChoice{.lane           = *lane,
                                        .evict_retained = evict,
                                        .ram_entry_id   = ram_id,
                                        .disk_entry_id  = disk_id};
            selected_reuse = reuse;
            selected_dirty = instance_.program->has_retained_lane(*lane);
        };

        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { continue; }
            ensure_lane_plan(request, lane);
            const Plan& plan          = request->lane_plans[lane].value();
            const std::uint32_t reuse = plan.summary().reusable_prompt_tokens;
            if (instance_.program->can_admit_lane(lane, plan)) {
                consider_vram(lane, reuse, false);
            }
        }
        if (ram_plan != nullptr && ram_reuse > 0) {
            consider_host(ram_reuse, ram_entry_id, 0, first_host_lane(*ram_plan, false), false);
        }
        if (disk_plan != nullptr && disk_reuse > 0) {
            consider_host(disk_reuse, 0, disk_entry_id, first_host_lane(*disk_plan, false), false);
        }
        if (selected) { return selected; }

        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) { continue; }
            ensure_lane_plan(request, lane);
            const Plan& plan          = request->lane_plans[lane].value();
            const std::uint32_t reuse = plan.summary().reusable_prompt_tokens;
            if (instance_.program->can_admit_lane_after_retained_eviction(lane, plan)) {
                consider_vram(lane, reuse, true);
            }
        }
        if (ram_plan != nullptr && ram_reuse > 0) {
            consider_host(ram_reuse, ram_entry_id, 0, first_host_lane(*ram_plan, true), true);
        }
        if (disk_plan != nullptr && disk_reuse > 0) {
            consider_host(disk_reuse, 0, disk_entry_id, first_host_lane(*disk_plan, true), true);
        }
        return selected;
    }

    [[nodiscard]] AdmissionProgress remove_pending_error(const std::shared_ptr<Request>& request,
                                                         std::exception_ptr error) {
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        clear_protection_if_head(request);
        complete_error(request, std::move(error));
        return AdmissionProgress::ControlProgress;
    }

    void harvest_kv_copy_seconds(const std::shared_ptr<Request>& request) noexcept {
        if (request == nullptr) { return; }
        detail::run_secondary_cleanup([&] {
            const auto copies = instance_.program->harvest_kv_ram_copy_seconds();
            request->kv_ram_save_seconds += copies.save;
            request->kv_ram_load_seconds += copies.load;
        });
        detail::run_secondary_cleanup([&] {
            const auto copies = instance_.program->harvest_kv_disk_copy_seconds();
            request->kv_disk_save_seconds += copies.save;
            request->kv_disk_load_seconds += copies.load;
            request->kv_disk_h2d_seconds += copies.h2d;
            cumulative_stats_.kv_disk_h2d_seconds += copies.h2d;
        });
    }

    // A RequestError rejects one request, and a CacheRestoreFailure is confined to the optional
    // host bytes one request tried to reuse. Anything else is an Engine invariant or device
    // failure.
    [[nodiscard]] static bool is_request_local_error(const std::exception_ptr& error) {
        if (!error) { return false; }
        try {
            std::rethrow_exception(error);
        } catch (const RequestError&) { return true; } catch (const CacheRestoreFailure&) {
            return true;
        } catch (...) { return false; }
    }

    // Settles the hold's copies and returns its host claims; a failed restore also drops its
    // entry so planning stops offering it. Every step is best-effort.
    void release_copy_hold_host(CopyHold& hold) noexcept {
        detail::run_secondary_cleanup([&] { instance_.program->cancel_disk_restore(); });
        detail::run_secondary_cleanup([&] { instance_.program->synchronize_all(); });
        harvest_kv_copy_seconds(hold.request);
        if (hold.ram_claimed && !hold.ram_consumed) {
            detail::run_secondary_cleanup(
                [&] { instance_.program->release_ram_entry(hold.ram_entry_id); });
            hold.ram_claimed = false;
        }
        if (hold.restore_failed && hold.discard_failed_source && hold.ram_hit &&
            !hold.ram_consumed) {
            detail::run_secondary_cleanup(
                [&] { instance_.program->discard_ram_capture(hold.ram_entry_id); });
        }
        if (hold.disk_claimed && !hold.disk_consumed) {
            detail::run_secondary_cleanup(
                [&] { instance_.program->release_disk_entry(hold.disk_entry_id); });
            hold.disk_claimed = false;
        }
        if (hold.restore_failed && hold.discard_failed_source && hold.disk_hit &&
            !hold.disk_consumed) {
            detail::run_secondary_cleanup(
                [&] { instance_.program->invalidate_disk_entry(hold.disk_entry_id); });
        }
    }

    // Victims captured for the hold leave VRAM even when the hold ends without its restore:
    // their bundles already live in the RAM tier. Best-effort, after the hold's copies settled.
    void evict_copy_hold_victims(CopyHold& hold) noexcept {
        if (hold.victims_evicted) { return; }
        detail::run_secondary_cleanup([&] {
            for (const std::uint32_t victim :
                 std::span(hold.victim_lanes).first(hold.victim_count)) {
                instance_.program->evict_retained_lane(victim);
                invalidate_lane_plans(victim);
            }
        });
        hold.victims_evicted = true;
    }

    void drain_copy_hold_before_abort() noexcept {
        if (!copy_hold_) { return; }
        CopyHold& hold           = *copy_hold_;
        const std::uint32_t lane = hold.lane;
        release_copy_hold_host(hold);
        end_copy_hold(hold.request);
        evict_copy_hold_victims(hold);
        instance_.program->abort_lane(lane);
        copy_hold_.reset();
    }

    // A request that owns a lane failed: release its copy-hold, lane, staged prefill, and slot,
    // then fail it. Returns whether the failure is request-local, so the Engine continues.
    [[nodiscard]] bool fail_admitted_request(const std::shared_ptr<Request>& request,
                                             std::uint32_t lane, const std::exception_ptr& error) {
        if (copy_hold_ && copy_hold_->request == request) { drain_copy_hold_before_abort(); }
        if (!request->recovery_source_retained) { instance_.program->abort_lane(lane); }
        if (prefill_lane_ && *prefill_lane_ == lane) {
            instance_.request_memory.deactivate();
            prefill_lane_.reset();
        }
        if (slots_[lane] == request) { remove_completed_slot(lane); }
        request->decode_ready     = false;
        request->recovery_pending = false;
        const bool request_local  = is_request_local_error(error);
        // Whoever receives an error that ends the Engine must already find it unavailable.
        if (!request_local) { refuse_requests(); }
        complete_error(request, error);
        return request_local;
    }

    void refuse_requests() noexcept {
        std::lock_guard lock(queue_mutex_);
        failed_ = true;
    }

    static void mark_restore_failure(CopyHold& hold, const std::exception_ptr& error) {
        hold.restore_failed = true;
        try {
            std::rethrow_exception(error);
        } catch (const CacheRestoreFailure& failure) {
            hold.discard_failed_source = failure.kind() == CacheRestoreFailureKind::InvalidSource;
            hold.replan_restore        = failure.kind() == CacheRestoreFailureKind::StalePlan;
        }
    }

    // A host restore that failed before prefill consumed the prompt falls back to computing it.
    // A new request must not have produced anything yet; a retry keeps its lane and output.
    [[nodiscard]] static bool is_cache_restore_failure(const std::exception_ptr& error) {
        if (!error) { return false; }
        try {
            std::rethrow_exception(error);
        } catch (const CacheRestoreFailure&) { return true; } catch (...) {
            return false;
        }
    }

    [[nodiscard]] bool restore_failure_falls_back(const std::exception_ptr& error,
                                                  const Request& request) const {
        if (!is_cache_restore_failure(error)) { return false; }
        if (!copy_hold_ || (!copy_hold_->ram_hit && !copy_hold_->disk_hit) || !request.prompt ||
            prefill_lane_) {
            return false;
        }
        return copy_hold_->recovery_base ||
               (!request.cache_fallback && !request.begin && request.generated.empty());
    }

    // Fence queued readers before source cleanup or replanning. Invalid source bytes are
    // dropped; stale plans and destination failures keep the healthy source available.
    // Other lanes keep decoding while the failed restore's copies settle.
    [[nodiscard]] AdmissionProgress fail_host_restore(bool membership_empty,
                                                      const std::exception_ptr& error) {
        mark_restore_failure(copy_hold_.value(), error);
        if (membership_empty) { return finish_failed_restore(); }
        instance_.program->begin_copy_hold_cancel();
        return AdmissionProgress::CopyHold;
    }

    [[nodiscard]] AdmissionProgress finish_failed_restore() {
        CopyHold& hold                         = copy_hold_.value();
        const std::shared_ptr<Request> request = hold.request;
        const std::uint32_t lane               = hold.lane;
        release_copy_hold_host(hold);
        end_copy_hold(request);
        evict_copy_hold_victims(hold);
        if (hold.recovery_base) {
            // Refresh a stale host lookup once without restarting the output session or
            // its recovery attempt. Bound synchronous restore failures before cold fallback.
            const bool replan      = hold.replan_restore && hold.recovery_stale_retries == 0;
            BasePlan base          = std::move(*hold.recovery_base);
            const auto read_intent = hold.ram_read_intent;
            copy_hold_.reset();
            try {
                if (replan) {
                    release_recovery_lane(lane);
                    auto ram_plan = optional_host_reuse_plan(
                        [&] { return instance_.program->plan_ram_reuse(request->prompt, base); });
                    auto disk_plan = optional_host_reuse_plan(
                        [&] { return instance_.program->plan_disk_reuse(request->prompt, base); });
                    const auto tokens = [](const std::optional<Plan>& plan, bool ram) {
                        if (!plan) { return std::uint32_t{0}; }
                        const auto& summary = plan->summary();
                        const auto source =
                            ram ? PrefixReuseSource::HostRam : PrefixReuseSource::HostDisk;
                        return summary.reuse_source == source &&
                                       (ram ? summary.ram_entry_id : summary.disk_entry_id) != 0
                                   ? summary.reusable_prompt_tokens
                                   : 0;
                    };
                    const auto ram_tokens  = tokens(ram_plan, true);
                    const auto disk_tokens = tokens(disk_plan, false);
                    const bool ram         = ram_tokens >= disk_tokens;
                    if ((ram_tokens != 0 || disk_tokens != 0) &&
                        hold_recovery_restore(request, lane, ram,
                                              ram ? std::move(ram_plan.value())
                                                  : std::move(disk_plan.value()),
                                              base, read_intent, 1)) {
                        return AdmissionProgress::CopyHold;
                    }
                }
                recovery_cold_prefill(request, lane, base);
            } catch (...) {
                if (!fail_admitted_request(request, lane, std::current_exception())) { throw; }
                return AdmissionProgress::ControlProgress;
            }
            return AdmissionProgress::RanGpuUnit;
        }
        // A new request relinquishes its reservation, then normal FIFO admission rechecks the
        // cold reservation against its peers. It re-enters the queue before anything else
        // changes, so a failed insert still fails it through its lane.
        try {
            std::lock_guard lock(queue_mutex_);
            const auto position =
                std::lower_bound(pending_.begin(), pending_.end(), request->queue_order,
                                 [](const auto& queued, std::uint64_t order) {
                                     return queued->queue_order < order;
                                 });
            pending_.insert(position, request);
            request->pending_since = Clock::now();
            published_waiting_requests_.store(static_cast<std::uint32_t>(pending_.size()),
                                              std::memory_order_relaxed);
        } catch (...) {
            if (!fail_admitted_request(request, lane, std::current_exception())) { throw; }
            return AdmissionProgress::ControlProgress;
        }
        const bool replan = hold.replan_restore;
        // A lane reused in place that nothing has restored into or started on still holds its
        // retained conversation; keep it rather than discard it uncaptured.
        if (hold.restored || hold.prefill_attempted ||
            !instance_.program->has_retained_lane(lane)) {
            instance_.program->abort_lane(lane);
        }
        copy_hold_.reset();
        slots_[lane].reset();
        invalidate_lane_plans(lane);
        release_planning_state(request);
        request->lane.reset();
        request->budget.reset();
        request->admission_resources = {};
        if (chunked_execution_) {
            release_completion_claim(request);
            instance_.program->release_suspension_credit(request->id);
        }
        request->remaining_service_work = 0;
        request->backfill_epoch         = 0;
        request->backfill_class         = BackfillClass::None;
        if (!replan) {
            request->cache_fallback = true;
            ++cumulative_stats_.kv_cache_fallbacks;
            request->options.execution.force_cold_prefill = true;
        }
        publish_runtime_stats();
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress admit_complete(bool membership_empty) {
        if (!copy_hold_) { throw std::logic_error("admit-complete requires copy-hold state"); }
        CopyHold& hold                         = *copy_hold_;
        const std::uint32_t lane               = hold.lane;
        const std::shared_ptr<Request> request = hold.request;
        const std::uint64_t ram_entry_id       = hold.ram_entry_id;
        bool ram_claimed                       = hold.ram_claimed;
        bool ram_consumed                      = hold.ram_consumed;
        const std::uint64_t disk_entry_id      = hold.disk_entry_id;
        bool disk_claimed                      = hold.disk_claimed;
        bool disk_consumed                     = hold.disk_consumed;
        if (request == nullptr || slots_[lane] != request) {
            throw std::logic_error("copy-hold request is not occupying its lane");
        }

        auto copies_ready = [&] { return instance_.program->kv_copies_ready(); };

        std::exception_ptr error;
        try {
            if (!hold.victims_evicted) {
                if (!instance_.program->kv_ram_copies_ready()) {
                    if (!membership_empty) { return AdmissionProgress::CopyHold; }
                    instance_.program->wait_kv_ram_copies();
                }
                for (const std::uint32_t victim :
                     std::span(hold.victim_lanes).first(hold.victim_count)) {
                    instance_.program->evict_retained_lane(victim);
                    invalidate_lane_plans(victim);
                }
                hold.victims_evicted = true;
            }

            // While this hold was parked, peers' window grants may have spent the pages its
            // admission counted on, and retained lanes outside its victims still hold pages the
            // admission accounting does not see. Re-fit before anything reserves: free retained
            // lanes fund the reservation, and a reservation they cannot fund replans the
            // admission instead of failing the Program reservation, which is Engine-fatal.
            if (!hold.restored) {
                const auto reclaim = reclaim_retained_kv(lane, hold.plan.summary().admission, false,
                                                         membership_empty);
                if (reclaim == RetainedReclaim::Short) {
                    return fail_host_restore(membership_empty,
                                             std::make_exception_ptr(CacheRestoreFailure(
                                                 "admission KV entitlement no longer fits",
                                                 CacheRestoreFailureKind::StalePlan)));
                }
                if (reclaim == RetainedReclaim::Pending) { return AdmissionProgress::CopyHold; }
            }

            if (hold.fork_source && !hold.restored) {
                if (lane_plan_versions_[*hold.fork_source] != hold.fork_source_version) {
                    throw std::logic_error(
                        "resident fork source changed while transfer admission was held");
                }
                instance_.program->fork_retained_lane(lane, *hold.fork_source, hold.plan);
                if (!chunked_execution_) { remember_retry_ancestor(*request, *hold.fork_source); }
                hold.restored = true;
            }
            if (hold.ram_hit && !hold.restored) {
                // The restore reads the entry's block, which a capture may still be filling;
                // keep decoding members running until its copies have landed.
                if (!membership_empty && !instance_.program->ram_restore_ready(hold.ram_entry_id)) {
                    return AdmissionProgress::CopyHold;
                }
                instance_.program->restore_ram_entry(lane, hold.ram_entry_id, hold.plan);
                hold.restored = true;
            }
            if (hold.disk_hit && !hold.restored) {
                // Setup waits for other entries' window reads; keep decoding members
                // running until it can start without blocking.
                if (!membership_empty &&
                    !instance_.program->disk_restore_ready(hold.disk_entry_id)) {
                    return AdmissionProgress::CopyHold;
                }
                instance_.program->restore_disk_entry(lane, hold.disk_entry_id, hold.plan);
                hold.disk_restore_epoch = instance_.program->pending_disk_restore_ticket();
                hold.restored           = true;
            }
            instance_.program->pump_disk_restore();

            if (instance_.program->kv_disk_restore_failed()) {
                instance_.program->wait_kv_disk_copies();
            }
            if (!copies_ready() && !membership_empty) { return AdmissionProgress::CopyHold; }
            if (!copies_ready()) {
                instance_.program->wait_kv_ram_copies();
                instance_.program->wait_kv_disk_copies();
            } else {
                instance_.program->wait_kv_disk_copies();
            }

            instance_.program->wait_kv_ram_copies_on_compute();

            runtime::TransientRegion transient{};
            if (hold.needs_prefill) {
                const RequestPlanSummary summary = hold.plan.summary();
                instance_.request_memory.activate(summary.transient_bytes,
                                                  summary.transient_alignment);
                prefill_lane_                = lane;
                decode_rounds_since_prefill_ = 0;
                transient                    = instance_.request_memory.region();
            }
            end_copy_hold(request);
            const auto pace            = prefill_pace(hold.plan.summary().prompt_tokens -
                                                      hold.plan.summary().reusable_prompt_tokens);
            hold.prefill_attempted     = true;
            const auto prefill_started = Clock::now();
            const PrefillStepResult first = instance_.program->start_prefill_lane(
                lane, std::move(request->prompt), std::move(hold.plan), transient, pace,
                &request->output);
            if (hold.recovery_base) {
                request->recovery.prefill_seconds +=
                    std::chrono::duration<double>(Clock::now() - prefill_started).count();
            }
            const auto copies = instance_.program->harvest_kv_ram_copy_seconds();
            request->kv_ram_save_seconds += copies.save;
            request->kv_ram_load_seconds += copies.load;
            const auto disk_copies = instance_.program->harvest_kv_disk_copy_seconds();
            request->kv_disk_save_seconds += disk_copies.save;
            request->kv_disk_load_seconds += disk_copies.load;
            request->kv_disk_h2d_seconds += disk_copies.h2d;
            cumulative_stats_.kv_disk_h2d_seconds += disk_copies.h2d;
            if (hold.ram_hit) {
                instance_.program->finish_ram_restore(hold.ram_entry_id, hold.ram_read_intent);
                hold.ram_consumed = true;
                ram_consumed      = true;
            }
            if (hold.disk_hit) {
                instance_.program->consume_disk_entry(hold.disk_entry_id);
                hold.disk_consumed = true;
                disk_consumed      = true;
            }
            if (!first.complete && (!prefill_lane_ || *prefill_lane_ != lane)) {
                throw std::logic_error("partial prefill did not retain its execution owner");
            }
            const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
            copy_hold_.reset();
            (void)resolve_prefill_step(request, first, cancel_at_boundary);
            publish_runtime_stats();
            return AdmissionProgress::RanGpuUnit;
        } catch (...) { error = std::current_exception(); }
        if (restore_failure_falls_back(error, *request)) {
            return fail_host_restore(membership_empty, error);
        }
        if (copy_hold_ && is_cache_restore_failure(error)) {
            // The drain applies the source disposition after all readers finish.
            mark_restore_failure(copy_hold_.value(), error);
        }
        if (!copy_hold_) {
            if (ram_claimed && !ram_consumed) {
                detail::run_secondary_cleanup(
                    [&] { instance_.program->release_ram_entry(ram_entry_id); });
            }
            if (disk_claimed && !disk_consumed) {
                detail::run_secondary_cleanup(
                    [&] { instance_.program->release_disk_entry(disk_entry_id); });
            }
        }
        if (!fail_admitted_request(request, lane, error)) { std::rethrow_exception(error); }
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress admit_planned_request(const std::shared_ptr<Request>& request,
                                                          LaneChoice choice,
                                                          BackfillClass backfill_class,
                                                          std::uint64_t backfill_epoch) {
        if (!request->cache_fallback && Clock::now() >= request->deadline) {
            return remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting for admission")));
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (!erase_pending(request)) { return AdmissionProgress::None; }
            clear_protection_if_head(request);
            complete_cancelled(request);
            return AdmissionProgress::ControlProgress;
        }
        // Before this admission evicts or consumes a kept chat.
        if constexpr (requires { instance_.program->longest_kept_prefix(request->prompt); }) {
            if (!request->longest_kept_prefix) {
                request->longest_kept_prefix =
                    instance_.program->longest_kept_prefix(request->prompt);
            }
        }

        const std::uint32_t lane = choice.lane;
        bool ram_hit             = choice.ram_entry_id != 0;
        const bool disk_hit      = choice.disk_entry_id != 0;
        if (ram_hit && disk_hit) {
            throw std::logic_error("admission cannot claim both RAM and disk");
        }
        if (ram_hit) {
            if (!request->ram_plan ||
                request->ram_plan->summary().ram_entry_id != choice.ram_entry_id) {
                throw std::logic_error("selected RAM admission has no matching request plan");
            }
        } else if (disk_hit) {
            if (!request->disk_plan ||
                request->disk_plan->summary().disk_entry_id != choice.disk_entry_id) {
                throw std::logic_error("selected disk admission has no matching request plan");
            }
        } else if (!request->lane_plans[choice.fork_source.value_or(lane)]) {
            throw std::logic_error("selected admission lane has no request plan");
        }
        Plan& winning_plan = ram_hit ? request->ram_plan.value()
                             : disk_hit
                                 ? request->disk_plan.value()
                                 : request->lane_plans[choice.fork_source.value_or(lane)].value();

        bool ram_claimed  = false;
        bool disk_claimed = false;
        // Keep previously saved victims and new captures together for RAM eviction, but only
        // the latter belong to this admission and can be rolled back.
        std::array<std::uint64_t, kMaximumConcurrency> kept_ram_ids{};
        std::size_t kept_ram_count  = 0;
        std::size_t prior_ram_count = 0;
        const auto kept_ids         = [&] { return std::span(kept_ram_ids).first(kept_ram_count); };
        auto release_host_if_needed = [&]() {
            if (ram_claimed) {
                detail::run_secondary_cleanup(
                    [&] { instance_.program->release_ram_entry(choice.ram_entry_id); });
                ram_claimed = false;
            }
            if (disk_claimed) {
                detail::run_secondary_cleanup(
                    [&] { instance_.program->release_disk_entry(choice.disk_entry_id); });
                disk_claimed = false;
            }
        };
        auto rollback_ram_captures = [&]() {
            for (const std::uint64_t id : kept_ids().subspan(prior_ram_count)) {
                detail::run_secondary_cleanup([&] { instance_.program->discard_ram_capture(id); });
            }
            kept_ram_count = prior_ram_count;
        };

        // While other lanes decode, freeing host RAM for these captures must
        // not wait on a synchronous disk spill.
        bool others_decoding = false;
        for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
            others_decoding = others_decoding || (other != lane && slots_[other] != nullptr);
        }
        const bool captures_lane =
            instance_.program->has_retained_lane(lane) &&
            (ram_hit || disk_hit || choice.fork_source ||
             !instance_.program->retained_lane_extended_by(lane, winning_plan));
        // A full RAM tier is spilling an entry on the disk worker so that this
        // admission's captures can evict it instead of dropping it unsaved.
        // Keep decoding until the spill lands; nothing is claimed or captured yet.
        if (others_decoding && (choice.evict_retained || captures_lane) &&
            instance_.program->kv_ram_reclaim_pending()) {
            return AdmissionProgress::None;
        }
        auto defer_for_reclaim = [&]() {
            harvest_kv_copy_seconds(request);
            release_host_if_needed();
            rollback_ram_captures();
            return AdmissionProgress::None;
        };

        try {
            std::array<std::uint32_t, kMaximumConcurrency> victims{};
            std::size_t victim_count    = 0;
            const auto selected_victims = [&] { return std::span(victims).first(victim_count); };
            if (choice.evict_retained) {
                while (!instance_.program->can_admit_lane_after_releasing(lane, winning_plan,
                                                                          selected_victims())) {
                    std::optional<std::uint32_t> victim;
                    for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
                        if (other == lane || choice.protected_lanes[other] || slots_[other] ||
                            !instance_.program->has_retained_lane(other) ||
                            std::ranges::find(selected_victims(), other) !=
                                selected_victims().end()) {
                            continue;
                        }
                        if (!victim || instance_.program->retained_lane_precedes(other, *victim)) {
                            victim = other;
                        }
                    }
                    if (!victim) {
                        throw std::logic_error(
                            "selected admission cannot reclaim enough retained KV");
                    }
                    victims[victim_count++] = *victim;
                }
            }
            const bool saves_destination = captures_lane && !choice.preserve_source;
            if (saves_destination) { victims[victim_count++] = lane; }

            // Protect all selected saves before the first store, even when the old capture is
            // for the destination and its lane will be processed last.
            std::array<bool, kMaximumConcurrency> already_captured{};
            for (const auto victim : selected_victims()) {
                if (const auto existing = reclaim_capture(victim)) {
                    already_captured[victim] = true;
                    if (*existing != 0) {
                        kept_ram_ids[kept_ram_count++] = *existing;
                        prior_ram_count                = kept_ram_count;
                    }
                }
            }
            if (choice.preserve_source) {
                const auto source_lane        = choice.fork_source.value();
                bool deferred                 = false;
                std::uint64_t preserved_id    = 0;
                const auto ram_version_before = instance_.program->kv_ram_index_version();
                const bool preserved          = instance_.program->preserve_retained_lane(
                    source_lane, preserved_id, !others_decoding, deferred, kept_ids());
                if (deferred) { return AdmissionProgress::None; }
                if (!preserved || preserved_id == 0) {
                    const auto ram_version_after = instance_.program->kv_ram_index_version();
                    // Failed captures update drop counters and the RAM index. Those mutations
                    // must not make this request alternate indefinitely between failed sources.
                    for (std::uint32_t source = 0; source < max_concurrency_; ++source) {
                        if (request->preservation_unavailable[source] &&
                            request->preservation_ram_versions[source] == ram_version_before) {
                            request->preservation_ram_versions[source] = ram_version_after;
                        }
                    }
                    request->preservation_unavailable[source_lane]  = true;
                    request->preservation_ram_versions[source_lane] = ram_version_after;
                    request->preservation_lane_versions[source_lane] =
                        lane_plan_versions_[source_lane];
                    return AdmissionProgress::ControlProgress;
                }
                kept_ram_ids[kept_ram_count++] = preserved_id;
                choice.ram_entry_id            = preserved_id;
                ram_hit                        = true;
            }
            if (disk_hit) {
                const auto disk_summary = winning_plan.summary();
                if (!instance_.program->claim_disk_entry(
                        choice.disk_entry_id, disk_summary.disk_execution_frontier,
                        disk_summary.disk_hash_f_lo, disk_summary.disk_hash_f_hi,
                        disk_summary.reusable_prompt_tokens, disk_summary.disk_reuse_path,
                        disk_summary.disk_committed_generation)) {
                    request->disk_plan.reset();
                    release_host_if_needed();
                    return AdmissionProgress::None;
                }
                disk_claimed = true;
                instance_.program->prefetch_disk_plan(choice.disk_entry_id, winning_plan);
            }
            if (ram_hit) {
                instance_.program->claim_ram_entry(choice.ram_entry_id);
                ram_claimed = true;
            }
            for (const auto victim : selected_victims()) {
                if (already_captured[victim]) { continue; }
                std::uint64_t ram_id = 0;
                bool deferred        = false;
                // A dropped save doesn't bar eviction, but a deferred save keeps the lane
                // until the tier can settle the store.
                (void)instance_.program->capture_retained_lane(victim, &ram_id, !others_decoding,
                                                               &deferred, kept_ids());
                if (deferred) { return defer_for_reclaim(); }
                if (ram_id != 0) { kept_ram_ids[kept_ram_count++] = ram_id; }
            }
            // A partial reuse saves the old continuation without evicting the destination.
            if (saves_destination && !ram_hit && !disk_hit && !choice.fork_source &&
                winning_plan.summary().reusable_prompt_tokens != 0) {
                --victim_count;
            }
            if (choice.preserve_source) {
                victims[victim_count++] = lane;
                instance_.program->retarget_plan_to_ram(winning_plan, choice.ram_entry_id);
            }
            Plan selected_plan = std::move(winning_plan);
            if (ram_hit) {
                request->ram_plan.reset();
            } else if (disk_hit) {
                request->disk_plan.reset();
            } else {
                request->lane_plans[choice.fork_source.value_or(lane)].reset();
            }
            if (!erase_pending(request)) {
                const auto copies = instance_.program->harvest_kv_ram_copy_seconds();
                request->kv_ram_save_seconds += copies.save;
                request->kv_ram_load_seconds += copies.load;
                const auto disk_copies = instance_.program->harvest_kv_disk_copy_seconds();
                request->kv_disk_save_seconds += disk_copies.save;
                request->kv_disk_load_seconds += disk_copies.load;
                request->kv_disk_h2d_seconds += disk_copies.h2d;
                cumulative_stats_.kv_disk_h2d_seconds += disk_copies.h2d;
                release_host_if_needed();
                rollback_ram_captures();
                return AdmissionProgress::None;
            }
            release_planning_state(request);

            const RequestPlanSummary summary = selected_plan.summary();
            if (backfill_class == BackfillClass::Temporal) {
                if (!protection_ || protection_->epoch_id != backfill_epoch ||
                    summary.service_work_quanta > protection_->temporal_credit) {
                    throw std::logic_error("temporal backfill lost its protected credit");
                }
                protection_->temporal_credit -= summary.service_work_quanta;
            }
            clear_protection_if_head(request);

            const bool needs_prefill = summary.reusable_prompt_tokens < summary.prompt_tokens;
            request->original_output_tokens = summary.effective_output_tokens;
            request->budget.emplace(summary.effective_output_tokens,
                                    summary.effective_limit_reason);
            request->generated.reserve(summary.effective_output_tokens);
            request->lane                   = lane;
            request->admission_resources    = summary.admission;
            request->window_output_tokens   = summary.window_output_tokens;
            request->window_budget_origin   = summary.effective_output_tokens;
            request->suspension_bytes       = summary.suspension_bytes;
            request->remaining_service_work = summary.service_work_quanta;
            request->backfill_epoch         = backfill_epoch;
            request->backfill_class         = backfill_class;
            slots_[lane]                    = request;
            invalidate_lane_plans(lane);

            copy_hold_.emplace(CopyHold{
                .request     = request,
                .lane        = lane,
                .plan        = std::move(selected_plan),
                .fork_source = choice.preserve_source ? std::nullopt : choice.fork_source,
                .fork_source_version =
                    choice.fork_source ? lane_plan_versions_[*choice.fork_source] : 0,
                .ram_hit         = ram_hit,
                .ram_entry_id    = choice.ram_entry_id,
                .ram_claimed     = ram_claimed,
                .ram_read_intent = request->options.execution.cache_write ? CacheReadIntent::Consume
                                                                          : CacheReadIntent::Fork,
                .disk_hit        = disk_hit,
                .disk_entry_id   = choice.disk_entry_id,
                .disk_claimed    = disk_claimed,
                .victim_lanes    = victims,
                .victim_count    = victim_count,
                .needs_prefill   = needs_prefill,
            });
            begin_copy_hold(request);
            ram_claimed  = false;
            disk_claimed = false;
            publish_runtime_stats();
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            detail::run_secondary_cleanup([&] { instance_.program->synchronize_all(); });
            harvest_kv_copy_seconds(request);
            release_host_if_needed();
            if (!(copy_hold_ && copy_hold_->lane == lane)) { rollback_ram_captures(); }
            const bool claimed = slots_[lane] == request;
            if (copy_hold_ && copy_hold_->lane == lane) { drain_copy_hold_before_abort(); }
            if (claimed) {
                instance_.program->abort_lane(lane);
                if (prefill_lane_ && *prefill_lane_ == lane) {
                    instance_.request_memory.deactivate();
                    prefill_lane_.reset();
                }
                slots_[lane].reset();
                invalidate_lane_plans(lane);
            } else if (erase_pending(request)) {
                clear_protection_if_head(request);
            }
            const bool request_local = is_request_local_error(error);
            if (!request_local) { refuse_requests(); }
            complete_error(request, error);
            if (!request_local) { throw; }
            return AdmissionProgress::ControlProgress;
        }
        // The copy-hold owns the admission from here; admit_complete cleans up its own failures.
        if (build_round_membership().empty()) { return admit_complete(true); }
        return AdmissionProgress::CopyHold;
    }

    AdmissionProgress try_admit_one() {
        if (chunked_execution_) { return try_admit_windowed(); }
        bool control_progress                              = false;
        const std::vector<std::shared_ptr<Request>> queued = pending_snapshot();
        if (queued.empty()) {
            protection_.reset();
            return AdmissionProgress::None;
        }
        for (std::size_t head_index = 0; head_index < queued.size(); ++head_index) {
            const std::shared_ptr<Request>& head = queued[head_index];
            if (protection_ && protection_->head_request_id != head->id) { protection_.reset(); }
            if (head->cancelled.load(std::memory_order_acquire)) {
                if (erase_pending(head)) {
                    clear_protection_if_head(head);
                    complete_cancelled(head);
                    control_progress = true;
                }
                continue;
            }
            if (!head->cache_fallback && Clock::now() >= head->deadline) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::QueueTimeout,
                              "inference request expired while waiting for admission")));
                control_progress = true;
                continue;
            }

            try {
                ensure_base_plan(head);
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            const RequestPlanSummary& head_base = head->base_plan->summary();
            if (!admission_resources_fit(head_base.admission, admission_capacity_)) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::ContextLengthExceeded,
                              "request reservation exceeds Engine shared KV capacity")));
                control_progress = true;
                continue;
            }

            std::optional<LaneChoice> head_lane;
            try {
                if (ingress_entitlement_fits(head_base.admission)) {
                    head_lane = find_admission_lane(head);
                }
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            if (head_lane) {
                return admit_planned_request(head, *head_lane, BackfillClass::None, 0);
            }

            const ActiveAdmissionSet active = active_admission_set();
            if (active.size == 0) {
                throw std::logic_error("exclusive-feasible request cannot enter an idle Engine");
            }
            if (!protection_) {
                protection_.emplace(make_admission_protection(next_protection_epoch_++, head->id,
                                                              head_base.admission, active.span(),
                                                              admission_capacity_));
            }
            if (protected_head_safe_without_temporal(*protection_, active.span(),
                                                     admission_capacity_)) {
                protection_->phase = ProtectionPhase::Drain;
            }
            if (protection_->phase == ProtectionPhase::Drain) {
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }

            const std::uint64_t frontier_distance =
                protection_frontier_distance(*protection_, active.span());
            for (std::size_t i = head_index + 1; i < queued.size(); ++i) {
                const std::shared_ptr<Request>& candidate = queued[i];
                if (candidate->cancelled.load(std::memory_order_acquire)) {
                    if (erase_pending(candidate)) {
                        complete_cancelled(candidate);
                        control_progress = true;
                    }
                    continue;
                }
                if (!candidate->cache_fallback && Clock::now() >= candidate->deadline) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::QueueTimeout,
                                       "inference request expired while waiting for admission")));
                    control_progress = true;
                    continue;
                }

                try {
                    ensure_base_plan(candidate);
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                const RequestPlanSummary& candidate_base = candidate->base_plan->summary();
                if (!admission_resources_fit(candidate_base.admission, admission_capacity_)) {
                    (void)remove_pending_error(
                        candidate, std::make_exception_ptr(RequestError(
                                       RequestErrorKind::ContextLengthExceeded,
                                       "request reservation exceeds Engine shared KV capacity")));
                    control_progress = true;
                    continue;
                }

                if (!ingress_entitlement_fits(candidate_base.admission)) { continue; }
                std::optional<LaneChoice> candidate_lane;
                try {
                    candidate_lane = find_admission_lane(candidate);
                } catch (...) {
                    (void)remove_pending_error(candidate, std::current_exception());
                    control_progress = true;
                    continue;
                }
                if (!candidate_lane) { continue; }
                const auto& selected_plan =
                    candidate_lane->ram_entry_id != 0 ? candidate->ram_plan
                    : candidate_lane->disk_entry_id != 0
                        ? candidate->disk_plan
                        : candidate->lane_plans[candidate_lane->fork_source.value_or(
                              candidate_lane->lane)];
                if (!selected_plan) {
                    throw std::logic_error("admission lane has no selected reuse plan");
                }
                const RequestPlanSummary& candidate_plan = selected_plan.value().summary();

                const auto& protected_head = protection_.value();
                BackfillClass backfill     = BackfillClass::None;
                if (persistent_backfill_is_safe(protected_head, active.span(),
                                                candidate_plan.admission, admission_capacity_)) {
                    backfill = BackfillClass::Persistent;
                } else if (candidate_plan.service_work_quanta <= frontier_distance &&
                           candidate_plan.service_work_quanta <= protected_head.temporal_credit) {
                    backfill = BackfillClass::Temporal;
                }
                if (backfill != BackfillClass::None) {
                    return admit_planned_request(candidate, *candidate_lane, backfill,
                                                 protected_head.epoch_id);
                }
            }
            return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
        }
        protection_.reset();
        return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
    }

    // The interruption path considers only resident text plans that fit without releasing any
    // retained allocation or restoring host state. Active owners keep all lane entitlements.
    // Returns whether admission bound a lane, including a request-local failure after binding.
    [[nodiscard]] bool try_interrupt_prefill() {
        if (!prefill_lane_ || suspended_prefill_lane_ || !prefill_interruptible_ ||
            !shared_prefill_ || mixed_forward_min_tokens_ == 0 ||
            instance_.program->prefill_remaining_tokens(*prefill_lane_) <
                mixed_forward_min_tokens_ ||
            !instance_.program->prefill_suspendable(*prefill_lane_)) {
            return false;
        }
        if (chunked_execution_ && (live_transfer_ || growth_priority_ != 0 ||
                                   !kv_pressure_.allows_ingress(pressure_snapshot()))) {
            return false;
        }
        const auto queued = pending_snapshot();
        for (const auto& request : queued) {
            if (request->cancelled.load(std::memory_order_acquire) ||
                (!request->cache_fallback && Clock::now() >= request->deadline)) {
                continue;
            }
            if (request->prompt_summary.has_media) { return false; }
            try {
                ensure_base_plan(request);
                const auto& base = request->base_plan->summary();
                if (base.transient_bytes != 0 || !ingress_entitlement_fits(base.admission)) {
                    return false;
                }
                std::optional<LaneChoice> selected;
                std::uint32_t selected_reuse = 0;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if (slots_[lane]) { continue; }
                    ensure_lane_plan(request, lane);
                    const auto& plan   = request->lane_plans[lane].value();
                    const auto summary = plan.summary();
                    // Disposable turns must fork their cached source through ordinary admission.
                    if ((!request->options.execution.cache_write &&
                         summary.reusable_prompt_tokens != 0) ||
                        (instance_.program->has_retained_lane(lane) &&
                         summary.reusable_prompt_tokens == 0) ||
                        summary.transient_bytes != 0 ||
                        summary.prompt_tokens - summary.reusable_prompt_tokens >=
                            mixed_forward_min_tokens_ ||
                        !instance_.program->can_admit_lane(lane, plan)) {
                        continue;
                    }
                    if (!selected || summary.reusable_prompt_tokens > selected_reuse) {
                        selected       = LaneChoice{.lane = lane};
                        selected_reuse = summary.reusable_prompt_tokens;
                    }
                }
                if (!selected) { return false; }
                if (chunked_execution_) {
                    if (!admission_resources_fit(request->completion_resources,
                                                 admission_capacity_)) {
                        return false;
                    }
                    if (!claim_completion(request)) {
                        const auto& summary = request->lane_plans[selected->lane].value().summary();
                        if (!instance_.program->reserve_suspension_credit(
                                request->id, summary.suspension_bytes)) {
                            return false;
                        }
                    }
                }
                suspended_decode_rounds_since_prefill_ = decode_rounds_since_prefill_;
                suspended_prefill_lane_                = prefill_lane_;
                prefill_lane_.reset();
                instance_.request_memory.deactivate();
                prefill_interruptible_ = false;
                (void)admit_planned_request(request, *selected, BackfillClass::None, 0);
                if (chunked_execution_ && !request->budget && !request->begin &&
                    !(copy_hold_ && copy_hold_->request == request)) {
                    release_completion_claim(request);
                    instance_.program->release_suspension_credit(request->id);
                }
                suspended_prefill_must_advance_ = request->lane.has_value();
                return suspended_prefill_must_advance_;
            } catch (...) {
                // Once staged, failures follow the ordinary admitted-request cleanup path.
                // Planning errors before suspension belong to this queued request alone.
                if (suspended_prefill_lane_) { throw; }
                if (!is_request_local_error(std::current_exception())) { throw; }
                (void)remove_pending_error(request, std::current_exception());
                return false;
            }
        }
        return false;
    }

    void resume_suspended_prefill() {
        if (!suspended_prefill_lane_ || prefill_lane_ || copy_hold_) { return; }
        const auto lane = *suspended_prefill_lane_;
        if (!slots_[lane] || slots_[lane]->decode_ready) {
            throw std::logic_error("suspended prefill lost its occupying request");
        }
        instance_.program->resume_prefill_lane(lane);
        prefill_lane_ = lane;
        suspended_prefill_lane_.reset();
        decode_rounds_since_prefill_    = suspended_decode_rounds_since_prefill_;
        prefill_interruptible_          = !suspended_prefill_must_advance_;
        suspended_prefill_must_advance_ = false;
        publish_runtime_stats();
    }

    [[nodiscard]] BatchedGeneratedRound decode_round(const RoundMembership& live) {
        const auto lanes = live.lane_span();
        if constexpr (requires { instance_.program->speculation_logging(); }) {
            if (instance_.program->speculation_logging()) {
                std::array<std::uint64_t, kMaximumConcurrency> ids{};
                for (std::size_t row = 0; row < lanes.size(); ++row) {
                    ids[row] = slots_[lanes[row]]->id;
                }
                return instance_.program->decode_batch(lanes, live.budget_span(),
                                                       std::span(ids).first(lanes.size()));
            }
        }
        return instance_.program->decode_batch(lanes, live.budget_span());
    }

    // With `owner`, the round is mixed: the prefill owner's next step runs in the same target
    // forward (Program::decode_batch_with_prefill) and resolves after the decode rows.
    void run_decode_round(const RoundMembership& membership,
                          std::optional<std::uint32_t> owner = std::nullopt) {
        RoundMembership live;
        for (std::size_t index = 0; index < membership.size; ++index) {
            const std::uint32_t lane = membership.lanes[index];
            const auto& request      = slots_[lane];
            if (request != nullptr && request->cancelled.load(std::memory_order_acquire)) {
                if (copy_hold_ && copy_hold_->lane == lane) { drain_copy_hold_before_abort(); }
                if (!instance_.program->retain_reusable_lane(lane)) {
                    instance_.program->abort_lane(lane);
                }
                complete_cancelled(request);
                continue;
            }
            live.lanes[live.size]   = lane;
            live.budgets[live.size] = membership.budgets[index];
            ++live.size;
        }
        if (live.empty()) {
            if (owner) { run_prefill_step(); }
            return;
        }

        const std::span<const std::uint32_t> lanes = live.lane_span();
        std::optional<PrefillStepResult> owner_step;
        BatchedGeneratedRound round;
        const auto started = Clock::now();
        if (owner) {
            MixedGeneratedRound mixed =
                instance_.program->decode_batch_with_prefill(lanes, live.budget_span(), *owner);
            round = mixed.round;
            owner_step.emplace(mixed.prefill);
        } else {
            round = decode_round(live);
        }
        // Rows the target could not sample fail alone after the others commit (row_errors).
        std::array<std::uint8_t, kMaximumConcurrency> failed{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            failed[row] = round.row_errors[row] != nullptr ? 1U : 0U;
            if (failed[row] && owner_step) {
                throw std::logic_error("a mixed decode round reported a row error");
            }
        }
        std::array<std::uint8_t, kMaximumConcurrency> cancelled{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            cancelled[row] =
                slots_[lanes[row]]->cancelled.load(std::memory_order_acquire) ? 1U : 0U;
        }

        if (round.row_stride == 0 ||
            (!round.row_counts.empty() && round.row_counts.size() != lanes.size()) ||
            round.tokens.size() < static_cast<std::size_t>(round.row_stride) * lanes.size()) {
            throw std::logic_error("decode batch returned an invalid ragged layout");
        }

        std::array<std::uint32_t, kMaximumConcurrency> accepted{};
        std::array<std::uint8_t, kMaximumConcurrency> terminal{};
        std::array<std::uint8_t, kMaximumConcurrency> rejected{};
        std::array<std::uint8_t, kMaximumConcurrency> invalid_tool_output{};
        std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
        std::array<StopTokenKind, kMaximumConcurrency> stop_token_kinds{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (failed[row]) { continue; }
            const std::uint32_t lane = lanes[row];
            const auto& request      = slots_[lane];
            const std::uint32_t count =
                round.row_counts.empty() ? 1U : static_cast<std::uint32_t>(round.row_counts[row]);
            if (count == 0 || count > round.row_stride) {
                throw std::logic_error("decode batch returned an invalid licensed row extent");
            }
            const auto row_tokens =
                round.tokens.subspan(row * round.row_stride, static_cast<std::size_t>(count));
            if (cancelled[row]) {
                (void)request->output.preview_terminal(FinishReason::Cancelled);
                accepted[row]       = 0;
                terminal[row]       = 1;
                finish_reasons[row] = FinishReason::Cancelled;
                continue;
            }
            const OutputDecision decision = request->output.preview(
                row_tokens, request->budget->remaining(), request->budget->limit_reason());
            if (decision.reject_generated_round) {
                if (decision.accepted_tokens != 0 || decision.finished()) {
                    throw std::logic_error("output policy returned an invalid rejected round");
                }
                if (request->stop_suppression_active) {
                    throw std::logic_error(
                        "speculative sampler selected a suppressed model stop token");
                }
                rejected[row] = 1;
                enable_stop_suppression(request, lane);
            } else if (decision.accepted_tokens == 0 || decision.accepted_tokens > count) {
                // Non-terminal accepted_tokens < count is a structured-output prefix
                // (first completed tool call in a round sampled with model stops excluded).
                throw std::logic_error("output policy returned an invalid licensed prefix");
            }
            accepted[row] = decision.accepted_tokens;
            // Settle without retaining the bad continuation; abort only after joining the batch.
            invalid_tool_output[row] = decision.invalid_tool_output ? 1 : 0;
            terminal[row]            = decision.finished() && !decision.invalid_tool_output ? 1 : 0;
            finish_reasons[row]      = decision.finish_reason;
            stop_token_kinds[row]    = decision.stop_token_kind;
        }

        // The target holds no pending round for a failed row, so only the others resolve.
        RoundMembership resolved;
        std::array<std::uint32_t, kMaximumConcurrency> resolved_accepted{};
        std::array<std::uint8_t, kMaximumConcurrency> resolved_terminal{};
        std::array<std::uint8_t, kMaximumConcurrency> resolved_cancelled{};
        std::array<std::uint8_t, kMaximumConcurrency> resolved_rejected{};
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (failed[row]) { continue; }
            resolved_accepted[resolved.size]  = invalid_tool_output[row] ? 0 : accepted[row];
            resolved_terminal[resolved.size]  = terminal[row];
            resolved_cancelled[resolved.size] = cancelled[row];
            resolved_rejected[resolved.size]  = rejected[row];
            resolved.lanes[resolved.size++]   = lanes[row];
        }
        if (!resolved.empty()) {
            instance_.program->resolve_pending_batch(
                resolved.lane_span(),
                std::span<const std::uint32_t>(resolved_accepted.data(), resolved.size),
                std::span<const std::uint8_t>(resolved_terminal.data(), resolved.size),
                std::span<const std::uint8_t>(resolved_cancelled.data(), resolved.size),
                std::span<const std::uint8_t>(resolved_rejected.data(), resolved.size));
            ++cumulative_stats_.decode_rounds;
            if (owner_step) { ++cumulative_stats_.mixed_decode_rounds; }
            cumulative_stats_.decode_row_rounds += resolved.size;
            // At most kMaximumConcurrency rows times a verification width: far below 2^32.
            cumulative_stats_.widest_decode_round_tokens =
                std::max(cumulative_stats_.widest_decode_round_tokens,
                         static_cast<std::uint32_t>(resolved.size) * round.row_stride);
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (!failed[row] && !cancelled[row] && !rejected[row] && !invalid_tool_output[row]) {
                cumulative_stats_.committed_decode_tokens += accepted[row];
            }
        }
        publish_hot_runtime_counters();

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (failed[row]) { continue; }
            const std::uint32_t lane = lanes[row];
            const auto request       = slots_[lane];
            if (rejected[row]) {
                request->output.discard_preview();
                continue;
            }
            if (invalid_tool_output[row]) {
                const auto tokens = round.tokens.subspan(row * round.row_stride, accepted[row]);
                fail_invalid_tool_output(
                    request, tokens, finish_reasons[row],
                    tool_token_source(lane, accepted[row] - 1, round.row_stride));
                continue;
            }
            if (terminal[row]) {
                const auto tokens = round.tokens.subspan(row * round.row_stride, accepted[row]);
                record_tool_truncation(request, tokens, round.row_stride);
            }
            ChannelLogprobs token_logprobs;
            if (!cancelled[row]) {
                const std::size_t first_slot = row * round.row_stride;
                const auto row_tokens =
                    round.tokens.subspan(first_slot, static_cast<std::size_t>(accepted[row]));
                request->generated.insert(request->generated.end(), row_tokens.begin(),
                                          row_tokens.end());
                request->budget->commit(accepted[row]);
                consume_service_work(request, accepted[row]);
                token_logprobs =
                    collect_token_logprobs(*request, round.logprobs, first_slot, row_tokens);
            }
            if (!cancelled[row]) {
                const auto row_tokens = round.tokens.subspan(
                    row * round.row_stride, static_cast<std::size_t>(accepted[row]));
                if (round.cycle_exclusions[row]) {
                    const auto total = ++request->cycle_exclusions;
                    const auto count = ++request->attempt_cycle_exclusions;
                    const auto root  = request->generated.size() - accepted[row] + 1;
                    if (count == 1) { request->exclusion_positions[0] = root; }
                    if (count == 10) { request->exclusion_positions[1] = root; }
                    if (count == 20) { request->exclusion_positions[2] = root; }
                    if ((total & (total - 1)) == 0 || count == 1 || count == 10 || count == 20) {
                        publish_recovery(request, RecoveryEventKind::CycleExclusion,
                                         "reasoning_cycle");
                    }
                }
                observe_repetition(request, row_tokens);
            }
            auto published = commit_output_preview(request, std::move(token_logprobs));
            if (!terminal[row]) { synchronize_stop_suppression(request, lane); }
            if (!request->first_token && accepted[row] != 0) {
                request->first_token = Clock::now();
            }
            if constexpr (kShortLoopCuts) {
                if (!cancelled[row] &&
                    cut_short_loop(request, published, finish_reasons[row], accepted[row])) {
                    continue;
                }
            }
            if (recover_reasoning_limit(request, published, finish_reasons[row])) { continue; }
            if (filter_reasoning_replay(request, published, finish_reasons[row])) { continue; }
            if (recover_persistent_reasoning(request, published, finish_reasons[row])) { continue; }
            if (terminal[row] || !hold_repeating_reasoning(*request, published, accepted[row])) {
                append_output(request, std::move(published), terminal[row] == 0);
            }
            if (terminal[row]) {
                finish_generation(request, finish_reasons[row], stop_token_kinds[row]);
            } else {
                (void)handle_repeated_content(request, true);
            }
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            if (!failed[row]) { continue; }
            const std::uint32_t lane = lanes[row];
            const auto request       = slots_[lane];
            if (cancelled[row]) {
                // A cancellation observed at this boundary wins, as for the committed rows.
                instance_.program->abort_lane(lane);
                complete_cancelled(request);
                continue;
            }
            if (!fail_admitted_request(request, lane, round.row_errors[row])) {
                std::rethrow_exception(round.row_errors[row]);
            }
        }
        if (failed != std::array<std::uint8_t, kMaximumConcurrency>{}) { publish_runtime_stats(); }

        if (owner_step) {
            const auto request = slots_[*owner];
            if (replaced_prompt(*request)) {
                request->recovery.prefill_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
            }
            const bool cancel_at_boundary = request->cancelled.load(std::memory_order_acquire);
            if (resolve_prefill_step(request, *owner_step, cancel_at_boundary)) {
                publish_runtime_stats();
            }
        }
        if constexpr (requires { instance_.program->poll_decode_expert_refill(); }) {
            if (instance_.program->has_decode_expert_refill() && !prefill_lane_ &&
                !suspended_prefill_lane_ && recovery_queue_.empty()) {
                bool allow = false;
                {
                    std::scoped_lock lock(queue_mutex_);
                    allow = pending_.empty() && !stopping_;
                }
                if (allow) { instance_.program->poll_decode_expert_refill(); }
            }
        }
        // The Program paces the rechecks itself, so that under load they run as often as when idle.
        // A round that starts while one still runs waits for it on the helper.
        if constexpr (requires { instance_.program->recheck_experts(); }) {
            (void)instance_.program->recheck_experts();
        }
    }

    void fail_executor(const std::exception_ptr& error) noexcept {
        refuse_requests();
        {
            std::scoped_lock execution_lock(execution_mutex_);
            drain_copy_hold_before_abort();
            detail::run_secondary_cleanup(
                [&] { instance_.program->shutdown_kv_tiers(load_progress_); });
        }
        fail_all(error);
    }

    void fail_all(const std::exception_ptr& error) noexcept {
        std::scoped_lock execution_lock(execution_mutex_);
        std::vector<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.assign(pending_.begin(), pending_.end());
            pending_.clear();
            published_waiting_requests_.store(0, std::memory_order_relaxed);
        }
        drain_copy_hold_before_abort();
        std::optional<std::uint32_t> unsettled_lane;
        if (live_transfer_) {
            unsettled_lane = live_transfer_->lane;
            detail::run_secondary_cleanup([&] {
                instance_.program->synchronize_all();
                instance_.program->discard_suspended(live_transfer_->request->id);
                unsettled_lane.reset();
            });
            if (!unsettled_lane) { live_transfer_.reset(); }
        }
        const auto publish_failure = [&](const std::shared_ptr<Request>& request) {
            end_copy_hold(request);
            // An unsettled transfer still owns its target state until Engine teardown.
            if (!live_transfer_ || live_transfer_->request != request) {
                detail::run_secondary_cleanup([&] { retire_request(request); });
            }
            publish_error_result(request, error);
        };
        const auto parked = suspended_;
        for (const auto& request : parked) { publish_failure(request); }
        pressure_victims_.clear();
        if (prefill_lane_) {
            instance_.request_memory.deactivate();
            prefill_lane_.reset();
        }
        suspended_prefill_lane_.reset();
        protection_.reset();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                // Publication outlives retirement of the slot that owns this reference.
                const auto request = slots_[lane];
                if (unsettled_lane != lane && !request->recovery_source_retained) {
                    instance_.program->abort_lane(lane);
                }
                publish_failure(request);
            }
        }
        for (const auto& request : pending) { publish_failure(request); }
    }

    // Waits, holding `lock` on the queue mutex, until `wake` or the maintenance deadline. Until
    // then a Program with resident expert records to recheck does so in small steps. They run here
    // and not as a maintenance deadline, which would end the disk tier's idle period each time.
    // The step releases `lock`, since submit() must never queue behind it.
    template <class Wake>
    void wait_idle(std::unique_lock<std::mutex>& lock, const Wake& wake,
                   const std::optional<Clock::time_point>& deadline) {
        if constexpr (requires { instance_.program->recheck_experts(); }) {
            while (!wake()) {
                lock.unlock();
                std::optional<std::chrono::milliseconds> interval;
                {
                    std::scoped_lock execution_lock(execution_mutex_);
                    interval = instance_.program->recheck_experts();
                }
                lock.lock();
                if (!interval) { break; }
                const auto next = Clock::now() + *interval;
                if (deadline && *deadline <= next) { break; }
                if (queue_cv_.wait_until(lock, next, wake)) { return; }
            }
        }
        if (deadline) {
            queue_cv_.wait_until(lock, *deadline, wake);
        } else {
            queue_cv_.wait(lock, wake);
        }
    }

    [[nodiscard]] std::exception_ptr take_score_failure() noexcept {
        std::lock_guard lock(queue_mutex_);
        return std::exchange(score_failure_, nullptr);
    }

    // Called with the execution lock, which a failing score() held: no unit may follow it.
    void rethrow_score_failure() {
        if (const std::exception_ptr error = take_score_failure()) {
            std::rethrow_exception(error);
        }
    }

    void worker_loop() noexcept {
        // Once a decode-ready donor exists, successful binds spend frozen free-lane debt without
        // refund. A maximal decode is the only operation that refreshes it.
        DecodeAdmissionBurst decode_admission_burst;
        bool stable_decode_epoch = false;
        for (;;) {
            const bool control_changed = control_dirty_.exchange(false, std::memory_order_acquire);
            if (const std::exception_ptr error = take_score_failure()) {
                fail_executor(error);
                return;
            }
            std::optional<Clock::time_point> maintenance_deadline;
            if constexpr (requires { instance_.program->idle_lane_deadline(); }) {
                try {
                    std::scoped_lock execution_lock(execution_mutex_);
                    // Deadline wakes enter here before the ordinary scheduler body. Stop disk
                    // idle maintenance before any expiry capture/reclaim touches the tiers.
                    instance_.program->set_cache_idle(false);
                    if (!copy_hold_ && !live_transfer_) {
                        if (const auto lane = instance_.program->expire_idle_lane()) {
                            invalidate_lane_plans(*lane);
                            publish_runtime_stats();
                        }
                        maintenance_deadline = instance_.program->idle_lane_deadline();
                    }
                    bool pending = false;
                    {
                        std::scoped_lock lock(queue_mutex_);
                        pending = !pending_.empty() || stopping_;
                    }
                    const auto refill_poll = instance_.program->service_expert_refill(
                        !pending && !prefill_lane_ && !suspended_prefill_lane_ && !copy_hold_ &&
                        !live_transfer_);
                    if (refill_poll) {
                        const auto deadline = Clock::now() + *refill_poll;
                        if (!maintenance_deadline || deadline < *maintenance_deadline) {
                            maintenance_deadline = deadline;
                        }
                    }
                } catch (...) {
                    fail_executor(std::current_exception());
                    return;
                }
            }
            if (stable_decode_epoch && !control_changed && recovery_queue_.empty()) {
                try {
                    std::scoped_lock execution_lock(execution_mutex_);
                    rethrow_score_failure();
                    refresh_execution_windows();
                    const RoundMembership membership = build_round_membership();
                    const bool blocked =
                        std::any_of(slots_.begin(), slots_.end(), [](const auto& request) {
                            return request && request->growth_blocked;
                        });
                    if (!membership.empty() && !blocked && !live_transfer_ && suspended_.empty()) {
                        run_decode_round(membership);
                        continue;
                    }
                    stable_decode_epoch = false;
                } catch (...) {
                    fail_executor(std::current_exception());
                    return;
                }
            }
            stable_decode_epoch = false;
            bool idle           = false;
            {
                std::scoped_lock lock(queue_mutex_);
                idle = !stopping_ && pending_.empty() && suspended_.empty() && !live_transfer_;
            }
            for (std::uint32_t lane = 0; idle && lane < max_concurrency_; ++lane) {
                idle = slots_[lane] == nullptr;
            }
            // With no bound or queued request, finish copies that cannot wait for another
            // round. The maintenance deadline asks for a later poll but yields to ingress.
            if constexpr (requires { instance_.program->poll_idle_expert_movement(); }) {
                if (idle) {
                    try {
                        std::scoped_lock execution_lock(execution_mutex_);
                        if (const auto poll = instance_.program->poll_idle_expert_movement()) {
                            const auto deadline = Clock::now() + *poll;
                            if (!maintenance_deadline || deadline < *maintenance_deadline) {
                                maintenance_deadline = deadline;
                            }
                        }
                    } catch (...) {
                        fail_executor(std::current_exception());
                        return;
                    }
                }
            }
            // Cache-tier calls take the tiers' own locks and may wait on disk
            // maintenance; submit() must never queue behind them on queue_mutex_.
            // Idle spill is opportunistic: if the readiness query or spill request fails, the
            // worker polls again below, and a broken device fails the next scheduled request.
            bool copies_ready = false;
            if (idle && !copy_hold_) {
                try {
                    copies_ready = instance_.program->kv_copies_ready();
                    if (copies_ready) { instance_.program->set_cache_idle(true); }
                    // NOLINTNEXTLINE(bugprone-empty-catch): opportunistic spill; see above.
                } catch (...) {}
            }
            {
                std::unique_lock lock(queue_mutex_);
                if (idle && copies_ready) {
                    const auto wake = [&] {
                        return stopping_ || score_failure_ != nullptr || !pending_.empty() ||
                               control_dirty_.load(std::memory_order_acquire);
                    };
                    try {
                        wait_idle(lock, wake, maintenance_deadline);
                    } catch (...) {
                        // Thrown by an idle recheck, which runs without the queue lock.
                        fail_executor(std::current_exception());
                        return;
                    }
                    // A deadline is a control boundary even when ingress stays empty.
                    if (maintenance_deadline && Clock::now() >= *maintenance_deadline &&
                        !stopping_ && pending_.empty()) {
                        continue;
                    }
                } else if (idle) {
                    queue_cv_.wait_for(lock, std::chrono::milliseconds(20),
                                       [&] { return stopping_ || !pending_.empty(); });
                }
                if (stopping_) {
                    lock.unlock();
                    {
                        std::scoped_lock execution_lock(execution_mutex_);
                        // A hold the caller already cancelled finishes as cancelled.
                        detail::run_secondary_cleanup([&] {
                            if (copy_hold_ && copy_hold_->cancel_pending) {
                                cancel_lane(copy_hold_->lane);
                            }
                        });
                        // A drained hold's lane never settled its restore: it is not retained.
                        const std::uint32_t held_lane =
                            copy_hold_ ? copy_hold_->lane : kMaximumConcurrency;
                        drain_copy_hold_before_abort();
                        retain_active_lanes_for_shutdown(held_lane);
                        detail::run_secondary_cleanup(
                            [&] { instance_.program->shutdown_kv_tiers(load_progress_); });
                    }
                    fail_all(std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down")));
                    return;
                }
            }

            try {
                instance_.program->set_cache_idle(false);
                std::scoped_lock execution_lock(execution_mutex_);
                rethrow_score_failure();
                const bool have_pending          = expire_pending_requests();
                const auto cancelled_at_boundary = snapshot_cancellations();
                cancel_active_requests(cancelled_at_boundary);
                if (chunked_execution_) {
                    const auto parked = suspended_;
                    for (const auto& request : parked) {
                        if (request->cancelled.load(std::memory_order_acquire))
                            complete_cancelled(request);
                    }
                    if (advance_live_transfer()) { continue; }
                    if (!live_transfer_ && !pressure_victims_.empty()) {
                        if (plan_kv_pressure()) { continue; }
                    }
                    refresh_execution_windows();
                    if (!live_transfer_ && !copy_hold_ && !prefill_lane_) {
                        const auto snapshot = pressure_snapshot();
                        kv_pressure_.observe(snapshot, !build_round_membership().empty());
                        if (growth_priority_ == 0 && try_resume_live_request()) { continue; }
                    }
                }
                resume_suspended_prefill();
                const RoundMembership membership = build_round_membership();

                std::uint32_t active_slots = 0;
                for (const auto& request : slots_) {
                    if (request != nullptr) { ++active_slots; }
                }
                decode_admission_burst.observe_membership(max_concurrency_, active_slots,
                                                          membership.size);

                const auto run_membership_decode = [&] {
                    run_decode_round(membership);
                    decode_admission_burst.complete_decode();
                };

                // A cancelled or failed hold's fenced copies settle while the others decode.
                if (copy_hold_ && (copy_hold_->cancel_pending || copy_hold_->restore_failed)) {
                    if (!membership.empty() && !instance_.program->copy_hold_cancel_settled()) {
                        run_membership_decode();
                    } else if (copy_hold_->cancel_pending) {
                        cancel_lane(copy_hold_->lane);
                    } else {
                        (void)finish_failed_restore();
                    }
                    continue;
                }

                if (copy_hold_) {
                    const bool held_in_membership =
                        membership_contains(membership, copy_hold_->lane);
                    if (held_in_membership) {
                        throw std::logic_error(
                            "copy-hold lane must not join decode membership before admit-complete");
                    }
                    if (!membership.empty() && !held_in_membership &&
                        !instance_.program->kv_ram_copies_ready()) {
                        run_membership_decode();
                    } else {
                        const AdmissionProgress progress = admit_complete(membership.empty());
                        if (progress == AdmissionProgress::CopyHold && !membership.empty() &&
                            !membership_contains(membership, copy_hold_.value().lane)) {
                            run_membership_decode();
                        }
                    }
                    continue;
                }

                if (prefill_lane_) {
                    if (have_pending &&
                        (membership.empty() || decode_admission_burst.allows_admission())) {
                        if (try_interrupt_prefill()) {
                            if (!membership.empty()) { decode_admission_burst.consume_admission(); }
                            continue;
                        }
                        if (suspended_prefill_lane_) { resume_suspended_prefill(); }
                    }
                    // A Shared-pace owner advances once per mixed_forward_rounds decode rounds:
                    // inside the last of them when the Program can mix its step into the round,
                    // otherwise as a separate step after them.
                    if (prefill_pace(instance_.program->prefill_remaining_tokens(*prefill_lane_)) ==
                            PrefillPace::Shared &&
                        !membership.empty()) {
                        const auto& owner = slots_[*prefill_lane_];
                        if (owner == nullptr || owner->decode_ready) {
                            throw std::logic_error("staged prefill lane has invalid request state");
                        }
                        const bool mixable = instance_.program->prefill_mixable(*prefill_lane_);
                        const std::uint32_t rounds_before_step =
                            mixable ? mixed_forward_rounds_ - 1U : mixed_forward_rounds_;
                        if (decode_rounds_since_prefill_ < rounds_before_step) {
                            run_membership_decode();
                            ++decode_rounds_since_prefill_;
                            continue;
                        }
                        if (mixable) {
                            run_decode_round(membership, prefill_lane_);
                            decode_admission_burst.complete_decode();
                            decode_rounds_since_prefill_ = 0;
                            continue;
                        }
                    }
                    run_prefill_step();
                    decode_rounds_since_prefill_ = 0;
                    continue;
                }

                if (!live_transfer_ && pressure_victims_.empty() && start_generation_recovery()) {
                    continue;
                }

                if (live_transfer_) {
                    if (!membership.empty()) {
                        run_membership_decode();
                    } else {
                        std::unique_lock lock(queue_mutex_);
                        queue_cv_.wait_for(lock, std::chrono::milliseconds(1));
                    }
                    continue;
                }

                if (have_pending &&
                    (membership.empty() || decode_admission_burst.allows_admission())) {
                    const AdmissionProgress progress = try_admit_one();
                    if (progress == AdmissionProgress::RanGpuUnit ||
                        progress == AdmissionProgress::CopyHold) {
                        if (!membership.empty()) { decode_admission_burst.consume_admission(); }
                        continue;
                    }
                    if (progress == AdmissionProgress::ControlProgress && membership.empty()) {
                        continue;
                    }
                }

                if (plan_kv_pressure()) { continue; }

                if (!membership.empty()) {
                    run_membership_decode();
                    stable_decode_epoch = !have_pending && suspended_.empty() && !live_transfer_;
                    continue;
                }
            } catch (...) {
                fail_executor(std::current_exception());
                return;
            }
        }
    }

    Instance& instance_;
    const std::uint32_t max_concurrency_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const AdmissionResources admission_capacity_;
    const std::uint32_t context_capacity_;
    LoadProgress load_progress_;
    const bool generation_recovery_;
    const ReasoningLimitAction reasoning_limit_action_;
    const bool shared_prefill_;
    const std::uint32_t mixed_forward_rounds_;
    const std::uint32_t mixed_forward_min_tokens_;

    mutable std::mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::deque<std::shared_ptr<Request>> recovery_queue_;
    std::size_t outstanding_        = 0;
    std::uint64_t next_request_id_  = 1;
    std::uint64_t next_queue_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<std::uint32_t> prefill_lane_;
    // A suspended text owner retains its lane/KV/GDN but has no transient lease. Only one
    // short prefill may run before it resumes; another nonzero chunk replenishes allowance.
    std::optional<std::uint32_t> suspended_prefill_lane_;
    bool prefill_interruptible_                          = false;
    bool suspended_prefill_must_advance_                 = false;
    std::uint32_t suspended_decode_rounds_since_prefill_ = 0;
    // Decode rounds run since the prefill owner's last step.
    std::uint32_t decode_rounds_since_prefill_ = 0;
    std::optional<CopyHold> copy_hold_;

    struct LiveTransfer {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
        bool restoring     = false;
        ExecutionWindow window;
    };

    const bool chunked_execution_;
    static constexpr std::uint32_t kResumeMarginTokens = 8192;
    KvPressurePolicy kv_pressure_;
    std::vector<std::shared_ptr<Request>> completion_cohort_;
    std::deque<std::shared_ptr<Request>> suspended_;
    std::optional<LiveTransfer> live_transfer_;
    std::deque<std::shared_ptr<Request>> pressure_victims_;
    AdmissionResources pressure_growth_{};
    std::uint64_t growth_priority_    = 0;
    std::uint64_t window_head_id_     = 0;
    std::uint32_t window_head_bypass_ = 0;
    std::array<std::uint64_t, kMaximumConcurrency> lane_plan_versions_{};

    struct RetainedCapture {
        std::uint64_t version = 0;
        std::uint64_t ram_id  = 0;
    };

    std::array<RetainedCapture, kMaximumConcurrency> reclaim_captures_{};
    std::optional<AdmissionProtection> protection_;
    std::uint64_t next_protection_epoch_ = 1;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    mutable RuntimeStats latest_disk_stats_; // disk fields only; guarded by stats_mutex_
    mutable std::uint64_t latest_disk_sequence_ = 0;
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    static_assert(std::atomic<bool>::is_always_lock_free);
    std::atomic<std::uint64_t> published_computed_prefill_tokens_{0};
    std::atomic<std::uint64_t> published_committed_decode_tokens_{0};
    std::atomic<std::uint64_t> published_decode_rounds_{0};
    std::atomic<std::uint64_t> published_decode_row_rounds_{0};
    std::atomic<std::uint64_t> published_mixed_decode_rounds_{0};
    std::atomic<std::uint32_t> published_widest_decode_round_tokens_{0};
    std::atomic<std::uint32_t> published_waiting_requests_{0};
    std::atomic<bool> control_dirty_{true};
    bool stopping_ = false;
    bool failed_   = false;
    // The failure of a score(), which runs on its caller's thread, until the worker acts on it.
    std::exception_ptr score_failure_;
    std::thread worker_;

    friend int drive_scripted_recovery<Instance>(ConcurrentExecutor& executor);
};

} // namespace ninfer::runtime
