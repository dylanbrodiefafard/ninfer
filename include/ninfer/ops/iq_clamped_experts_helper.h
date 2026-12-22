#pragma once

#include "ninfer/ops/iq_expert_record.h"
#include "ninfer/ops/moe_helper_signal.h"

#include <hip/hip_runtime_api.h> // hipStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// DeepSeek-V4.1-Flash second-GPU expert helper (Radeon AI PRO R9700, gfx1201). The helper holds
// routed-expert records the RTX 5090 does not, and for one decode or verify round, or one prefill
// sub-chunk, of one layer returns the weighted sum of its experts' outputs per participating
// token as BF16 partials; the 5090 adds its own experts and the shared expert. The operand planes
// are the helper mailbox's packet planes: per column 5120 int8 activation codes and 160 FP32
// scales in, 5120 BF16 partials out.

// Token capacity of one call: a prefill sub-chunk of up to 4096 columns.
inline constexpr std::int32_t kIqHelperMaxTokens = 4096;

// Activation groups per column: the A8 activation is int8 per 32 with one FP32 scale.
inline constexpr std::int32_t kIqActivationGroup  = 32;
inline constexpr std::int32_t kIqActivationGroups = kIqExpertHidden / kIqActivationGroup; // 160

// Expert id of a route entry the helper does not own. Every id outside [0, width) is inactive;
// this is the value producers write.
inline constexpr std::int32_t kIqHelperInactiveExpert = -1;

/**
 * The tokens' expert input as the A8 activation the RTX 5090 quantized: x[t,k] is the exact
 * product codes[t,k] * scales[t, k / 32].
 *
 *   codes   int8 [max_tokens][5120], 16-byte aligned.
 *   scales  FP32 [max_tokens][160], 16-byte aligned; finite.
 */
struct IqHelperActivations {
    const std::int8_t* codes = nullptr;
    const float* scales      = nullptr;
};

/**
 * The route entries of the compact tokens as two planes, entry e = 6 t + j holding route slot j
 * of compact token t:
 *
 *   experts  I32 [max_tokens][6], 4-byte aligned: an expert id in [0, width) or
 *            kIqHelperInactiveExpert.
 *   weights  FP32 [max_tokens][6], 4-byte aligned: the entry's route weight, finite.
 */
struct IqHelperRoutes {
    const std::int32_t* experts = nullptr;
    const float* weights        = nullptr;
};

/**
 * One layer's helper-owned experts, resident in the helper's device memory.
 *
 *   records  U64 [width], 8-byte aligned: for each expert the helper owns, the
 *            kIqRecordAlignment-aligned device address of its record in the layer's codec
 *            pair (ninfer/ops/iq_expert_record.h). Entries of experts that no active route
 *            names are not read.
 *   codecs   the layer's codec pair; passed by value, so a captured graph keeps it.
 *
 * The record table and the records are read on the device when the call executes and must not
 * change until it completes.
 */
struct IqHelperExpertBank {
    const std::uint64_t* records = nullptr;
    IqExpertCodecPair codecs;
    std::int32_t width = kIqExpertsPerLayer;

    // Mixed only. Immutable I32 [width] tags (iq_expert_codec_tag) made with `slots`, and the
    // launch bounds by codec, including all records eligible for this phase, not just this
    // packet's routes.
    const std::int32_t* row_codecs = nullptr;
    IqCodecSlots slots             = {};
    IqCodecCounts gate_up_eligible{};
    IqCodecCounts down_eligible{};
};

/**
 * Device operands of one iq_clamped_experts_helper call, with N = min(max(*tokens, 0), max_tokens)
 * compact tokens read on the device when the call executes.
 *
 *   tokens      I32 [1], 4-byte aligned: the compact token count.
 *   max_tokens  host value in [1, kIqHelperMaxTokens]: the extent every plane below is sized for.
 *   x           IqHelperActivations: rows [0, N) are the tokens' expert input.
 *   routes      IqHelperRoutes: rows [0, N) of both planes are the tokens' route entries in slot
 *               order j = 0..5. An active entry names an expert the bank owns; an inactive entry
 *               may appear anywhere in a row, and its weight is not read. A token may name an
 *               expert more than once (each entry contributes).
 *   bank        IqHelperExpertBank.
 *   y           BF16 bits [max_tokens][5120], 16-byte aligned, disjoint from every other operand:
 *               rows [0, N) receive the output; rows [N, max_tokens) are not written. y may be host
 *               memory mapped into the device (the helper mailbox's response payload): the call
 *               writes it with plain stores, so an observer on another agent needs a system-scope
 *               release after them, the completion signal or a later one in stream order.
 *   completion  MoeHelperCompletionSignal (ninfer/ops/moe_helper_signal.h), at every max_tokens;
 *               flag disjoint from every other operand, value disjoint from y.
 */
struct IqClampedExpertsHelperArgs {
    const std::int32_t* tokens = nullptr;
    std::int32_t max_tokens    = 0;
    IqHelperActivations x;
    IqHelperRoutes routes;
    IqHelperExpertBank bank;
    std::uint16_t* y = nullptr;
    MoeHelperCompletionSignal completion;
};

/**
 * Device workspace of iq_clamped_experts_helper for every call with max_tokens <= this
 * max_tokens: the route grouping, the A8 down-projection input and the FP32 per-route
 * contributions. Storage is device_bytes(max_tokens, schedule) bytes, of which 120 KiB per token
 * holds contributions. It is allocated on the device current at construction and must not overlap
 * any call operand (unchecked). A completed homogeneous call leaves its counters zero. Mixed
 * grouping overwrites the counts and bases for each Work packet; mapped Skip clears them. Calls
 * sharing a workspace must be ordered on one stream or by explicit dependencies. After an
 * incomplete call, the owner must reset() before reuse because the counters may be inconsistent.
 */
class IqClampedExpertsHelperWorkspace {
public:
    /** Allocates and zeroes the workspace; max_tokens in [1, kIqHelperMaxTokens]. */
    explicit IqClampedExpertsHelperWorkspace(
        std::int32_t max_tokens, IqExpertSchedule schedule = IqExpertSchedule::Homogeneous);

    /**
     * Device bytes a workspace for max_tokens allocates; throws std::invalid_argument outside
     * [1, kIqHelperMaxTokens].
     */
    [[nodiscard]] static std::size_t
    device_bytes(std::int32_t max_tokens,
                 IqExpertSchedule schedule = IqExpertSchedule::Homogeneous);
    ~IqClampedExpertsHelperWorkspace();

    IqClampedExpertsHelperWorkspace(const IqClampedExpertsHelperWorkspace&)            = delete;
    IqClampedExpertsHelperWorkspace& operator=(const IqClampedExpertsHelperWorkspace&) = delete;

    [[nodiscard]] std::int32_t max_tokens() const noexcept { return max_tokens_; }

    [[nodiscard]] int device() const noexcept { return device_; }

    [[nodiscard]] IqExpertSchedule schedule() const noexcept { return schedule_; }

    [[nodiscard]] std::byte* base() const noexcept { return base_; }

    /**
     * Zeroes the counters on `stream` (asynchronously), restoring the state of a fresh workspace.
     * No call using this workspace may be in flight or queued ahead of it on another stream; the
     * next call must follow it in stream order. Throws std::runtime_error when the memset cannot
     * be queued.
     */
    void reset(hipStream_t stream);

private:
    std::byte* base_         = nullptr;
    std::int32_t max_tokens_ = 0;
    int device_              = 0;
    IqExpertSchedule schedule_;
};

/**
 * Op: iq_clamped_experts_helper
 *
 * Math, for each compact token t < N with x_t = x[t,:] and its active route entries
 * (e_j, w_j) = (routes.experts[t,j], routes.weights[t,j]):
 *
 *   E_e(x)  = D_e (SiLU(min(G_e x, 10)) * clamp(U_e x, -10, 10))
 *   y[t,:]  = sum_j w_j E_{e_j}(x_t)
 *
 * with SiLU(z) = z / (1 + exp(-z)) and * elementwise, where G_e, U_e [2304][5120] and
 * D_e [5120][2304] are expert e's record decoded exactly (ninfer/ops/iq_expert_record.h). A token
 * with no active entry gets y[t,:] = 0 exactly. There is no shared expert.
 *
 * Numeric: the oracle evaluates the formula in FP64 from the represented x (code times scale),
 * the decoded weights and the FP32 route weights; it does not quantize.
 *
 * Implementation profile A8 (the profile of every GGUF-coded matrix of the target): the
 * products of the int8 weight codes and x's int8 codes are summed exactly in int32 per 32-K
 * sub-block and multiplied by the sub-block's integer scale level 2 s + 1 (for the per-16-scale
 * IQ2_XS and IQ1_M, each 16-K half by its own level, the two products added in int32); each
 * sub-block integer times x's FP32 group scale is accumulated in FP32 per super-block, which is
 * then scaled by the row's d / 8 and accumulated over a fixed super-block range (gate|up: two
 * ranges of 10, down: three of 3), and the range sums are added in range order. An MXFP4 plane has
 * one power-of-two scale per row and sub-block and no row scale: each sub-block integer is
 * multiplied by the FP32 product of that scale and x's group scale and accumulated over the range
 * directly. An MXB3 plane has
 * one level 8 >> o per row and sub-block, o the sub-block's exponent offset, and the row factor
 * 2^(B - 134) in the place of d / 8. SiLU, the clamps and the product are FP32. The product h is
 * quantized per (token, route, 32 intermediate rows) to int8 with scale amax / 127 and codes rint(h
 * / scale) (round to nearest even), and the down projection takes those codes and scales the same
 * way. That quantization dominates the error against the oracle (about 1e-2 relative L2); each
 * route's contribution w_j E_{e_j}(x_t) is FP32, a token's contributions are summed in FP32 in slot
 * order j = 0..5 starting from +0, and the sum is rounded once to BF16 (round to nearest even).
 *
 * Every arithmetic step of a token is the same whatever the other tokens of the call, max_tokens
 * or the token's position: y[t,:] is bit-identical for identical x_t, route entries and records.
 * No float atomics.
 *
 * Execution: asynchronous kernel launches on `stream`, no host synchronization. N, routes, table,
 * records, x and the completion value are read on the device at execution, so a captured HIP
 * graph stays valid while their contents change; its shape depends only on max_tokens and the
 * codec pair. The workspace must belong to the current device and have max_tokens() >=
 * args.max_tokens. Invalid extents, codecs, completion signal, alignment, operand aliasing (y
 * against the other operands; the workspace is not checked) or workspace throw
 * std::invalid_argument before any work is queued; a launch failure throws std::runtime_error.
 */
void iq_clamped_experts_helper(const IqClampedExpertsHelperArgs& args,
                               IqClampedExpertsHelperWorkspace& workspace, hipStream_t stream);

} // namespace ninfer::ops
