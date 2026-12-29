#pragma once

// The host thread that drives a prefill step's forward while the Engine's thread runs rounds: both
// wait on the host for routed experts in every MoE layer, so neither can queue the other's work.

#include "core/expert_stall_watch.h"
#include "targets/mistral5/impl/leaf_namespace.h"

#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stop_token>
#include <thread>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

/**
 * Runs one task at a time on a thread of its own, which has made CUDA device `device` current. The
 * owner calls start, then join, from one thread. The destructor waits for a running task; what the
 * task uses must outlive that.
 */
class PrefillWorker {
public:
    // `prefill_watch` supplies progress during a healthy, potentially long task and must
    // outlive the worker. Null means the caller has no device progress source.
    PrefillWorker(int device, const ExpertStallWatch* prefill_watch);
    PrefillWorker(const PrefillWorker&)            = delete;
    PrefillWorker& operator=(const PrefillWorker&) = delete;

    // Hands over a task. Throws std::logic_error before the previous one was joined.
    void start(std::function<void()> task);

    // Whether a task was started and not joined.
    [[nodiscard]] bool started() const noexcept { return started_; }

    // Whether the started task has returned or thrown, so that join does not wait.
    [[nodiscard]] bool finished() const;
    // Waits for the started task and rethrows what it threw; nothing to do without one.
    void join();

private:
    void run(const std::stop_token& stop, int device);

    mutable std::mutex mutex_;
    std::condition_variable_any changed_;
    std::function<void()> task_; // empty when none is waiting or running
    std::exception_ptr failure_;
    bool started_ = false; // the owner's thread only
    ExpertStallWatch join_watch_;
    std::jthread thread_; // last: it uses the members above
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
