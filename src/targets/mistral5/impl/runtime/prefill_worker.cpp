#include "targets/mistral5/impl/runtime/prefill_worker.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

PrefillWorker::PrefillWorker(int device, const ExpertStallWatch* prefill_watch)
    : join_watch_([prefill_watch]() noexcept {
          return prefill_watch != nullptr ? prefill_watch->activity() : ExpertStallActivity{};
      }),
      thread_([this, device](const std::stop_token& stop) { run(stop, device); }) {}

void PrefillWorker::start(std::function<void()> task) {
    if (started_) { throw std::logic_error("prefill worker: the previous task was not joined"); }
    {
        const std::lock_guard lock(mutex_);
        task_ = std::move(task);
    }
    started_ = true;
    changed_.notify_all();
}

bool PrefillWorker::finished() const {
    const std::lock_guard lock(mutex_);
    return started_ && !task_;
}

void PrefillWorker::join() {
    if (!started_) { return; }
    // The worker can still be running a whole prefill, so only silence of its progress source
    // counts against this join, not time spent waiting for the task as a whole.
    const ExpertStallWatch::Wait wait(&join_watch_, ExpertStallPhase::PrefillWorkerJoin);
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [this] { return !task_; });
    started_ = false;
    if (failure_) { std::rethrow_exception(std::exchange(failure_, nullptr)); }
}

void PrefillWorker::run(const std::stop_token& stop, int device) {
    CUDA_CHECK(cudaSetDevice(device));
    std::unique_lock lock(mutex_);
    while (changed_.wait(lock, stop, [this] { return static_cast<bool>(task_); })) {
        lock.unlock();
        std::exception_ptr failure;
        try {
            task_();
        } catch (...) { failure = std::current_exception(); }
        lock.lock();
        failure_ = failure;
        task_    = nullptr;
        changed_.notify_all();
    }
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
