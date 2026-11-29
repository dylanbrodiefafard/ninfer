#pragma once

// ninfer::ops::detail - the job table of the routed-expert Ops (Flash-Next's moe_experts and
// DeepSeek-V4.1-Flash's iq_clamped_experts): the host-visible types and bounds that the shared
// grouping kernel (ops/kernel/moe_grouping.cuh) writes and the Ops' matmul and merge kernels
// read. Host-compiled; no device code.

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

// One job: up to `token tile` assignments of one expert, contiguous in the sorted assignment list.
struct alignas(16) MoeJob {
    std::int32_t expert; // routed expert id, or the geometry's shared-expert id
    std::int32_t begin;  // first sorted position
    std::int32_t count;  // assignments, in [1, token tile]
};

// Work-item counters one call's matmul launches may claim from (see moe_experts' persistent
// matmul kernel); a call with fewer persistent launches leaves the rest unused.
inline constexpr std::int32_t kMoeMatmulLaunches = 4;

// Device-side schedule of one call, written by the grouping kernel before any matmul launch:
//   job_count  jobs before the deferred ones, and all jobs (equal without a deferral)
//   next_item  per persistent matmul launch, the count of work-item claims issued so far (zeroed
//              by the grouping kernel)
struct MoeJobSchedule {
    std::int32_t job_count[2];
    std::int32_t next_item[kMoeMatmulLaunches];
};

// Upper bound of the job count of a call over `tokens` tokens with `top_k` routed entries per
// token over `experts` routed experts and token tile `tile`: sum over experts of ceil(n_e / tile),
// with at most min(experts, top_k T) experts holding the top_k T routed assignments, plus
// ceil(T / tile) shared-expert jobs when the geometry has a shared expert. Every term stays below
// 2^31 for top_k T below 2^31 / tile.
[[nodiscard]] constexpr std::int32_t moe_max_jobs(std::int32_t tokens, std::int32_t top_k,
                                                  std::int32_t experts, bool shared_expert,
                                                  std::int32_t tile) {
    const std::int32_t routed  = top_k * tokens;
    const std::int32_t holders = std::min(experts, routed);
    return (routed + holders * (tile - 1)) / tile +
           (shared_expert ? (tokens + tile - 1) / tile : 0);
}

} // namespace ninfer::ops::detail
