#pragma once

#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>

namespace ninfer::ops::detail {

// Expert-token assignments per token at a geometry: the k routed slots, then with a shared expert
// that expert as slot k (Flash-Next 11, Qwen4 9, Nano 10).
[[nodiscard]] constexpr std::int32_t moe_experts_slots(const MoeGeometry& geometry) {
    return geometry.top_k + (geometry.has_shared_expert() ? 1 : 0);
}

// Expert id of the shared expert in jobs: one past the routed ids.
[[nodiscard]] constexpr std::int32_t moe_experts_shared_expert(const MoeGeometry& geometry) {
    return geometry.experts;
}

// Tokens one job (one expert's group of assignments) holds at most: the MMA column tile. A CTA
// multiplies only the eight-token column blocks its job fills, so a wide tile costs no MMAs; it
// sets the shared-memory staging and how many jobs a popular expert splits into. An expert with
// more tokens than the tile has several jobs, and each reads its record (over PCIe when it is
// host-resident); since a token's k ids are distinct an expert holds at most T tokens, so
// every A16 expert has a single job up to T = 16, the decode and verification range. The A8
// profile serves prefill and has only the 64-token tile. The down projection of an MXFP4G32
// geometry at C = 16 does not use the jobs: it reads a record's active columns once per token.
[[nodiscard]] constexpr std::int32_t moe_experts_token_tile(std::int32_t tokens,
                                                            MoeActivationProfile profile) {
    if (profile == MoeActivationProfile::A8) { return 64; }
    if (tokens <= 256) { return 16; }
    if (tokens <= 1024) { return 32; }
    return 64;
}

// The shared expert's jobs for T tokens and token tile C: ceil(T / C), none without one.
[[nodiscard]] constexpr std::int32_t
moe_experts_shared_jobs(const MoeGeometry& geometry, std::int32_t tokens, std::int32_t tile) {
    return geometry.has_shared_expert() ? (tokens + tile - 1) / tile : 0;
}

// Upper bound of the job count for T tokens and token tile C at a geometry of E experts, k per
// token: sum over experts of ceil(n_e / C), with at most min(E, kT) routed experts holding the kT
// routed assignments, plus the shared jobs. Every term stays below 2^31 for T <= 16384.
[[nodiscard]] constexpr std::int32_t moe_experts_max_jobs(const MoeGeometry& geometry,
                                                          std::int32_t tokens, std::int32_t tile) {
    const std::int32_t routed  = geometry.top_k * tokens;
    const std::int32_t experts = std::min(geometry.experts, routed);
    return (routed + experts * (tile - 1)) / tile + moe_experts_shared_jobs(geometry, tokens, tile);
}

// Rows of MoeExpertsWorkspace::active for T tokens and token tile C: the sorted positions at C =
// 16, whose down projection selects columns by token, else the jobs.
[[nodiscard]] constexpr std::int32_t
moe_experts_active_rows(const MoeGeometry& geometry, std::int32_t tokens, std::int32_t tile) {
    return tile == 16 ? moe_experts_slots(geometry) * tokens
                      : moe_experts_max_jobs(geometry, tokens, tile);
}

// One job: up to C assignments of one expert, contiguous in the sorted assignment list.
struct alignas(16) MoeJob {
    std::int32_t expert; // [0,E) routed, E shared
    std::int32_t begin;  // first sorted position
    std::int32_t count;  // assignments, in [1,C]
};

// Matmul launches of one call, in stream order: gate|up and down over the jobs before the deferred
// ones (every job without a deferral), then gate|up and down over the deferred jobs.
inline constexpr std::int32_t kMoeMatmulLaunches = 4;

// The decode route serves calls of at most kMoeDecodeMaxTokens tokens with the A16 profile, no
// deferral and no local-expert subset, at a geometry of NVFP4G16 records only and an Fp8RowScale
// shared expert (Qwen4; see moe_decode_kernel). Its k T routed assignments fit one warp. Wider
// calls stay on the queued route, which is faster from T = 8 on even when the decode route groups
// 64 assignments (Qwen4 bench, 2 lanes x 4 tokens: 77 against 90 us).
inline constexpr std::int32_t kMoeDecodeMaxTokens = 4;

[[nodiscard]] constexpr bool moe_experts_decode_geometry(const MoeGeometry& geometry) {
    return geometry.record_codecs == MoeRecordCodecs::Nvfp4G16 && geometry.gated() &&
           geometry.shared_codec == MoeSharedCodec::Fp8RowScale &&
           kMoeDecodeMaxTokens * geometry.top_k <= 32;
}

[[nodiscard]] constexpr bool moe_experts_decode_route(const MoeGeometry& geometry,
                                                      std::int32_t tokens,
                                                      MoeActivationProfile profile, bool deferral,
                                                      bool local_experts) {
    return moe_experts_decode_geometry(geometry) && tokens <= kMoeDecodeMaxTokens &&
           profile == MoeActivationProfile::A16 && !deferral && !local_experts;
}

// Down row tiles of the widest registered geometry (H / 32: Flash-Next 80, Qwen4 64).
inline constexpr std::int32_t kMoeMaxRowTiles =
    static_cast<std::int32_t>(kFlashNextMoe.hidden / kMoeChunkRows);

// Device-side schedule of one call:
//   job_count    jobs before the deferred ones, and all jobs (equal without a deferral)
//   assignments  sorted positions in use
//   next_item    per matmul launch, the count of work-item claims issued so far: claim w takes item
//                w while w is below the launch's item count (zeroed by the grouping kernel; see
//                moe_expert_matmul_kernel)
//   arrivals     decode route only: per down row tile, the down CTAs that have stored their
//                contributions (zeroed by the decode gate|up kernel; see moe_decode_kernel)
// The grouping kernel writes job_count and next_item before any matmul launch.
struct MoeJobSchedule {
    std::int32_t job_count[2];
    std::int32_t assignments;
    std::int32_t next_item[kMoeMatmulLaunches];
    std::int32_t arrivals[kMoeMaxRowTiles];
};

// Workspace of one call, for T tokens, token tile C and a geometry with S slots per token
// (moe_experts_slots), hidden width H and intermediate width I:
//   jobs           [moe_experts_max_jobs(geometry, T, C)]: the shared expert's jobs, then the
//                  routed jobs read before the deferral wait, then the deferred experts' jobs
//   schedule       the job counts, work-item counters and decode arrivals (MoeJobSchedule)
//   sorted         I32 [ST]: assignment ids a = S t + slot, the shared expert's T assignments (if
//                  any) first in token order, then the routed ones grouped by ascending expert and
//                  in ascending a within an expert
//   weights        FP32 [ST]: the weight of the assignment at each sorted position (route_weights
//                  of its token and slot, shared_scale of its token for the shared expert), written
//                  by the gate|up work item of each job's first tile group for the down projection
//   gated          BF16 [ST][I]: the activation result (SiLU(G x) * U x, or act(U x) without a
//                  gate) of the assignment at each sorted position (the decode route, which has no
//                  sorted list: of assignment a at row a)
//   active         U32 [moe_experts_active_rows(geometry, T, C)][I/32], MXFP4G32 geometries only
//                  (else null): bit b of word w is set when the activation result of intermediate
//                  row 32 w + b is nonzero for the assignment at a sorted position (C = 16, a row
//                  per position) or for some assignment of a job (wider tiles, a row per job)
//   contributions  [ST][H]: weight * E(x) of assignment a at row a, computed in FP32 and
//                  stored as FP32 (`contributions`) when T <= kMoeFp32ContributionMaxTokens,
//                  else rounded once to BF16 (`contributions_bf16`); the other pointer is null
// and for the A8 profile only (null for A16), the moe_activation_quantize encodings of
//   x_codes, x_scales          E4M3 [T][H] and FP32 [T]: x, one row per token
//   gated_codes, gated_scales  E4M3 [ST][I] and FP32 [ST]: gated, one row per sorted position
//                              (written for the positions the call's jobs cover)
struct MoeExpertsWorkspace {
    MoeJob* jobs                      = nullptr;
    MoeJobSchedule* schedule          = nullptr;
    std::int32_t* sorted              = nullptr;
    float* weights                    = nullptr;
    std::uint16_t* gated              = nullptr;
    std::uint32_t* active             = nullptr;
    float* contributions              = nullptr;
    std::uint16_t* contributions_bf16 = nullptr;
    std::uint8_t* x_codes             = nullptr;
    float* x_scales                   = nullptr;
    std::uint8_t* gated_codes         = nullptr;
    float* gated_scales               = nullptr;
};

// One FP8_E4M3FN_ROW_BF16S RowScale matrix of a MoeSharedCodec::Fp8RowScale shared expert:
// row-major E4M3FN codes (K bytes per row, 16-byte aligned rows) and one BF16 multiplier per row.
struct MoeSharedFp8Matrix {
    const std::uint8_t* codes        = nullptr;
    const std::uint16_t* multipliers = nullptr;
};

// Raw device operands of one call. The launcher trusts the wrapper's validation: a registered
// geometry (kFlashNextMoe, kQwen4Moe or kNanoMoe) and shapes, dtypes, 16-byte alignment, 1 <=
// tokens <= 16384, and disjointness at it. Every shared-expert pointer is null without a shared
// expert.
struct MoeExpertsOperands {
    MoeGeometry geometry{};
    MoeActivationProfile profile          = MoeActivationProfile::A16;
    const std::uint16_t* x                = nullptr;
    const std::int32_t* expert_ids        = nullptr;
    const float* route_weights            = nullptr;
    const float* shared_scale             = nullptr;
    const std::uint64_t* expert_table     = nullptr;
    const std::uint64_t* deferred_slots   = nullptr; // null: no deferral
    cudaEvent_t deferred_ready            = nullptr;
    const float* matrix_scales            = nullptr;
    std::array<std::uint32_t, 3> f3_books = {};
    const std::uint8_t* shared_record     = nullptr; // MoeSharedCodec::Nvfp4Record
    // MoeSharedCodec::Fp8RowScale: gate, up, down.
    std::array<MoeSharedFp8Matrix, 3> shared_fp8 = {};
    const float* shared_matrix_scales            = nullptr;
    // Local-partial call (Flash-Next only): the U32 [16] local-expert bitset (assignments of other
    // experts are excluded) and the FP32 [2560,T] output; both null for an ordinary call, which
    // writes y.
    const std::uint32_t* local_experts = nullptr;
    float* partial                     = nullptr;
    std::uint16_t* y                   = nullptr;
    std::int32_t tokens                = 0;
};

void moe_experts_launch(const MoeExpertsOperands& operands, const MoeExpertsWorkspace& workspace,
                        cudaStream_t stream);

// moe_activation_quantize of x BF16 [tokens][H] into codes E4M3 [tokens][H] and scales FP32
// [tokens], H = geometry.hidden of a registered geometry; 1 <= tokens <= 16384, buffers 16-byte
// aligned (validated by the wrapper).
void moe_activation_quantize_launch(const MoeGeometry& geometry, const std::uint16_t* x,
                                    std::uint8_t* codes, float* scales, std::int32_t tokens,
                                    cudaStream_t stream);

} // namespace ninfer::ops::detail
