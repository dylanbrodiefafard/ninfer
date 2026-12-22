#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/expert_route.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/iq_expert_record.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// The token extent one iq_clamped_experts call admits: a prefill sub-chunk of up to 4096 columns.
inline constexpr std::int32_t kIqExpertsMaxTokens = 4096;

// An expert bitset is U32 [E / 32]: bit e % 32 of word e / 32 is set when expert e is local.
[[nodiscard]] constexpr std::int32_t iq_expert_mask_words(IqExpertRouting routing) {
    return iq_routing_experts(routing) / 32;
}

// The target's per-layer bitset, U32 [10].
inline constexpr std::int32_t kIqExpertMaskWords = iq_expert_mask_words(IqExpertRouting::Target);

/**
 * One layer's (or DSpark stage's) routed experts as iq_clamped_experts reads them. The table's
 * extent E is the true width: 192–320 for Target or 64 for DSpark.
 *
 *   records  I64 [E] on the device, the U64 bit pattern of each expert's record address: a
 *            kIqRecordAlignment-aligned record (ninfer/ops/iq_expert_record.h) in device memory or
 *            in device-mapped pinned host memory, read the same way. Entries of experts no
 *            computed route names are not read.
 *   codecs   the codec pair: GGUF IQ codecs for Target routing, {Mxfp4, Mxfp4} for Dspark;
 *            passed by value, so a captured CUDA Graph keeps it.
 *   routing  the grouping geometry: Target (320-row capacity, 6 routes) or DSpark (64, 3).
 *   native   optional Target-only I32 [10] bitset for source MXFP4 records. These records
 *            must all be locally executable, even when local_experts was built by a helper split.
 *            The IQ pair applies to the unmarked slots. Both groups merge in original slot order.
 *
 * Table and records are read on the device when the call executes and must not change until it
 * completes.
 */
struct IqExpertTable {
    Tensor records;
    IqExpertCodecPair codecs;
    IqExpertRouting routing = IqExpertRouting::Target;
    Tensor native           = {};

    // Mixed Target only. One iq_expert_codec_tag per row, made with `slots`.
    // The immutable launch bounds count all eligible records by codec, including selectable
    // copies, independently for the two projections. The local mask may only narrow that set.
    Tensor row_codecs  = {};
    IqCodecSlots slots = {};
    IqCodecCounts gate_up_eligible{};
    IqCodecCounts down_eligible{};
};

/**
 * Workspace bytes of iq_clamped_experts at `routing` for every T in [1, max_tokens]; max_tokens
 * in [1, kIqExpertsMaxTokens], else std::invalid_argument. For Target routing about 137 KiB per
 * token at T <= 48 and 77 KiB per token above (308 MiB at 4096); Dspark routing needs half.
 */
[[nodiscard]] std::size_t iq_clamped_experts_workspace_capacity_bytes(
    IqExpertRouting routing, std::int32_t max_tokens,
    IqExpertSchedule schedule = IqExpertSchedule::Homogeneous);

/**
 * Op: iq_clamped_experts
 *
 * Math, for each token t with x_t = x[:,t] and its computed route entries (e_j, w_j) =
 * (expert_ids[j,t], route_weights[j,t]), j in [0,K) (K = iq_routing_routes(experts.routing)):
 *
 *   E_e(x)  = D_e (SiLU(min(G_e x, 10)) * clamp(U_e x, -10, 10))
 *   y[:,t]  = sum_{computed j} w_j E_{e_j}(x_t)
 *
 * with SiLU(z) = z / (1 + exp(-z)) and * elementwise, where G_e, U_e [2304][5120] and D_e
 * [5120][2304] are expert e's record decoded exactly (ninfer/ops/iq_expert_record.h). Without
 * local_experts every active entry is computed; with it only active entries whose expert's bit
 * is set are computed (the RTX 5090 share of a helper split). For Target routing,
 * kInactiveExpertRoute names no expert; its weight is ignored and no record is read. A token with
 * no computed entry gets y[:,t] = +0 exactly. There is no shared expert.
 *
 * Logical shapes, with E the record table width: x an I8G32 activation [5120,T]
 * (ninfer/ops/i8g32_activation.h: x[k,t] is the exact product code times its group scale);
 * expert_ids I32 [K,T] with active ids distinct within each token and in [0,E); Target may also
 * use repeated inactive slots. Other out-of-range ids are clamped into [0,E) so a precondition
 * violation still touches only the documented buffers; route_weights
 * FP32 [K,T], finite; local_experts null or I32 [iq_expert_mask_words(experts.routing)] holding
 * U32 bit patterns; y FP32 [5120,T]; 1 <= T <= kIqExpertsMaxTokens. The plain tensors are
 * contiguous and 16-byte aligned, and y is disjoint from every input.
 *
 * Numeric: the oracle evaluates the formula in FP64 from the represented x, the decoded weights
 * and the FP32 route weights; it does not quantize. Implementation profile A8 (the profile of
 * every GGUF-coded matrix of the target): each 32-K sub-block's products of the int8 weight codes
 * and the activation codes are summed exactly in int32 (IQ2_XS and IQ1_M, whose levels are per
 * 16 K, sum each half separately and combine the halves with their integer levels 2 s + 1 in
 * int32; IQ2_XXS, MXB3_BOOK64 and VQ4B6_BOOK32 multiply their sum by its level), and that exact
 * integer, scaled by the row's d / 8 (MXB3_BOOK64: 2^(B - 134); VQ4B6_BOOK32: vq4_row_scale(B)) and
 * the activation's group scale, is accumulated in FP32. SiLU, the clamps and the product are FP32.
 * The product h is quantized per (route entry, 32 intermediate rows) by the I8G32 codec (scale amax
 * / 127, codes rint(h / scale)), which dominates the error against the oracle (about 1e-2 relative
 * L2), and the down projection takes those codes the same way. MXFP4 (the DSpark records) sums each
 * 32-K sub-block's code products exactly in int32 and scales that integer by the sub-block's 2^(s -
 * 128) and the activation's group scale, accumulating in FP32. Each entry's contribution w_j
 * E_{e_j}(x_t) is computed in FP32 and stored as FP32 for T <= 48 (decode and narrow verification
 * rounds), else rounded once to BF16 (relative error 2^-9); a token's contributions are summed in
 * FP32 in slot order j = 0..K-1 and stored as FP32. No float atomics: y is bit-identical for
 * identical inputs and T, and a token's column depends only on its own inputs at a given T.
 *
 * Effects: writes y and the workspace only. Records are immutable while enqueued work may read
 * them.
 *
 * Workspace: iq_clamped_experts_workspace_capacity_bytes(T) bytes from a 256-byte aligned arena
 * cursor; the allocations are released on return.
 *
 * Execution: asynchronous on stream with no host synchronization or readback. The table, records,
 * route entries and bitset are read on the device at execution, so a captured CUDA Graph is valid
 * for a fixed T, codec pair and tensor addresses while their contents change between replays; the
 * bitset must not change while the call runs. Invalid shapes, dtypes, alignment or aliasing throw
 * std::invalid_argument before any work is queued; a launch failure throws std::runtime_error.
 */
void iq_clamped_experts(const I8G32Activation& x, const Tensor& expert_ids,
                        const Tensor& route_weights, const IqExpertTable& experts,
                        const Tensor* local_experts, Tensor& y, WorkspaceArena& workspace,
                        cudaStream_t stream);

} // namespace ninfer::ops
