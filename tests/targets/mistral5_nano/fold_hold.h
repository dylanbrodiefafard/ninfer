#pragma once

// Holds the GDP fold of a round, so that a missing wait for it shows whatever the device's speed.

#include "targets/mistral5/impl/runtime/state.h"

#include "core/cuda_handles.h"
#include "core/device.h"
#include "ninfer/ops/gated_delta_product.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <stop_token>
#include <thread>

namespace ninfer::test {

// Holds every fold that `state` queues after the construction: queues a fold without columns, which
// changes nothing, on a stream of its own that a host function blocks, and State::fold_round makes
// each fold wait for the one before. Construct it between a round and its resolution. The hold ends
// with release(), after `limit`, or with this object, whichever comes first; the limit lets a
// caller block on work that rightly waits for the fold.
class FoldHold {
public:
    FoldHold(targets::mistral5_nano::State& state, std::int32_t open_lane,
             std::chrono::milliseconds limit) {
        CUDA_CHECK(cudaLaunchHostFunc(
            stream_.get(),
            [](void* released) { static_cast<std::atomic<bool>*>(released)->wait(false); },
            &released_));
        try {
            const std::array<ops::GdpFoldRow, 1> nothing{
                ops::GdpFoldRow{.state_slot = open_lane, .record_row = 0, .columns = 0}};
            state.fold_round(1, nothing, stream_.get());
            timer_ = std::jthread([this, limit](const std::stop_token& stop) {
                std::mutex mutex;
                std::unique_lock lock(mutex);
                std::condition_variable_any().wait_for(lock, stop, limit, [] { return false; });
                release();
            });
        } catch (...) {
            release(); // The stream's destructor waits for the host function.
            throw;
        }
    }

    ~FoldHold() { release(); }

    FoldHold(const FoldHold&)            = delete;
    FoldHold& operator=(const FoldHold&) = delete;

    void release() {
        released_ = true;
        released_.notify_all();
    }

    // Work that finished while this is true did not wait for the fold.
    [[nodiscard]] bool held() const { return !released_; }

private:
    std::atomic<bool> released_{false};
    CudaStream stream_; // Destroyed, and so finished, before released_.
    std::jthread timer_;
};

} // namespace ninfer::test
