#pragma once

#include "ninfer/ops/iq_clamped_experts.h"
#include "ops/kernel/moe_jobs.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Route entries per token of a routing; assignment a = K t + j is entry j of token t.
[[nodiscard]] constexpr std::int32_t iq_slots(IqExpertRouting routing) {
    return iq_routing_routes(routing);
}

// Tokens one job (one expert's group of assignments) holds at most, by the call's T: the decode
// route takes jobs of up to four tokens (T <= 4) or eight (T <= kIqDecodeRouteMaxTokens), with
// every weight read straight into registers; a per-16-scale codec's job of at most four tokens
// splits one MMA's eight columns into four tokens times two K halves, a larger job takes one MMA
// per half (ops/kernel/iq_expert_mma.cuh MmaMode); wider calls take the activation-staged route of
// 64-token jobs. The crossover at 48 is measured on the RTX 5090 (router-like routing over 192
// experts: the routes tie between 48 and 64 columns, and the staged route is faster above). An
// expert with more tokens than the tile has several jobs, each reading its record.
inline constexpr std::int32_t kIqDecodeRouteMaxTokens = 48;
inline constexpr std::int32_t kIqWideTokenTile        = 64;

[[nodiscard]] constexpr std::int32_t iq_experts_token_tile(std::int32_t tokens) {
    if (tokens <= 4) { return 4; }
    if (tokens <= kIqDecodeRouteMaxTokens) { return 8; }
    return kIqWideTokenTile;
}

[[nodiscard]] constexpr std::int32_t iq_experts_max_jobs(IqExpertRouting routing,
                                                         std::int32_t tokens) {
    return moe_max_jobs(tokens, iq_routing_routes(routing), iq_routing_experts(routing), false,
                        iq_experts_token_tile(tokens));
}

struct IqProjectionJobs {
    std::int32_t base[kIqPackCodecs];
    std::int32_t count[kIqPackCodecs];
};

// Per-route contributions are FP32 up to this T and BF16 above it.
inline constexpr std::int32_t kIqFp32ContributionMaxTokens = 48;

// Workspace of one call over T tokens (A = K T assignments with K the routing's routes,
// J = iq_experts_max_jobs(routing, T)):
//   jobs           [J]: every expert's jobs in ascending expert order
//   schedule       the job count (MoeJobSchedule::job_count[1])
//   sorted         I32 [A]: assignment ids grouped by ascending expert, ascending within one
//   h_codes        I8 [32, A, 72] and h_params FP32 [2, A, 72]: the I8G32 activation of the
//                  clamped SwiGLU product of the assignment at each sorted position (group-major
//                  with column capacity A)
//   contributions  [A][5120]: w E(x) of assignment a at row a, FP32 (`contributions`) for
//                  T <= kIqFp32ContributionMaxTokens, else BF16 (`contributions_bf16`); the other
//                  pointer is null
struct IqExpertsWorkspace {
    MoeJob* jobs                      = nullptr;
    MoeJobSchedule* schedule          = nullptr;
    std::int32_t* sorted              = nullptr;
    std::int8_t* h_codes              = nullptr;
    float* h_params                   = nullptr;
    float* contributions              = nullptr;
    std::uint16_t* contributions_bf16 = nullptr;
    MoeJob* down_jobs                 = nullptr; // mixed only, same bound as jobs
    IqProjectionJobs* projections     = nullptr; // mixed only, [gate/up, down]
};

// Raw device operands of one call. The launcher trusts the wrapper's validation: shapes, dtypes,
// alignment, 1 <= tokens <= kIqExpertsMaxTokens and disjointness.
struct IqExpertsOperands {
    const std::int8_t* x_codes         = nullptr; // I8G32 codes, group stride x_code_stride bytes
    const float* x_params              = nullptr; // I8G32 group parameters, x_param_stride floats
    std::int64_t x_code_stride         = 0;
    std::int64_t x_param_stride        = 0;
    const std::int32_t* expert_ids     = nullptr;
    const float* route_weights         = nullptr;
    const std::uint64_t* records       = nullptr;
    IqExpertRouting routing            = IqExpertRouting::Target;
    IqExpertCodecPair codecs           = {};
    const std::uint32_t* local_experts = nullptr; // null: every entry is computed
    const std::uint32_t* native        = nullptr; // Target-only, always local MXFP4 slots
    float* y                           = nullptr;
    std::int32_t tokens                = 0;
    std::int32_t width                 = 0;
    const std::int32_t* row_codecs     = nullptr;
    IqCodecSlots slots                 = {};
    IqCodecCounts gate_up_eligible{};
    IqCodecCounts down_eligible{};
};

void iq_clamped_experts_launch(const IqExpertsOperands& operands,
                               const IqExpertsWorkspace& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
