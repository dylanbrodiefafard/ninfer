#pragma once

#include "core/device.h"
#include "core/expert_stall_watch.h"

namespace ninfer::targets::mistral5 {

// The caller owns a recorded event covering the route-ID readback. Wait on its owner thread,
// allowing the optional host watchdog to report a blocked CUDA call; propagate CUDA errors.
inline void wait_for_route_ids(cudaEvent_t ready, ExpertStallWatch* watch) {
    ExpertStallWatch::Wait wait(watch, ExpertStallPhase::RouteIds);
    CUDA_CHECK(cudaEventSynchronize(ready));
    wait.completed();
}

} // namespace ninfer::targets::mistral5
