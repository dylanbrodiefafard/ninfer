#pragma once

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>

namespace ninfer::ops {

// Candidate DFlash p-less draft temperatures scored by the accept op's proposal calibration.
inline constexpr std::int32_t kPLessProposalCalibrationTemperatureCount = 8;
inline constexpr std::array<float, kPLessProposalCalibrationTemperatureCount>
    kPLessProposalCalibrationTemperatures = {0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.8f, 1.0f, 1.25f};

// The grid passed by value to the calibration kernel.
struct PLessProposalCalibrationGrid {
    float temperature[kPLessProposalCalibrationTemperatureCount];
};

// Caller-owned transient capacity for every draft-count and batch-size pair in the inclusive
// domains. token_domain is the fixed sampling profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);

// Caller-owned transient capacity for every packed-tree width and batch-size pair in the
// inclusive domains. Width is the packed verify width W (not K+1). Invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_tree_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_prepare_verify_inputs
 *
 * Math / indexing:
 *   For row b and 0<=j<=K:
 *     verify_ids[j,b] = anchors[b]                         when j=0
 *                       drafts[j-1,b]                     when 0<j<=Pcur[b]
 *                       anchors[b]                        otherwise;
 *     positions[j,b]  = base_positions[b] + min(j,Pcur[b]).
 *
 * Logical shapes:
 *   All tensors are contiguous I32. anchors/base_positions/current_extents are [B], drafts is
 *   [K,B] with K>=1 and B>=1, and verify_ids/positions are [K+1,B]. Each current extent is in
 *   [0,K]. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Writes every physical output element, including safe invalid-tail values. Inputs remain
 *   unchanged.
 *
 * Workspace:
 *   None.
 */
void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream);

/**
 * Prepare only the target verification ids when the caller already owns the matching position
 * matrix. Shapes and id semantics are identical to speculative_prepare_verify_inputs; the
 * existing positions remain untouched.
 */
void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream);

/**
 * Op: speculative_accept_greedy_drafts
 *
 * Algorithm:
 *   Independently for each row b, greedy mode accepts the longest available draft prefix matching
 *   target_tokens and commits the target token at the first mismatch (or the bonus column).
 *   Sampling mode applies configs[b] to each valid verification column, accepts draft i with
 *   probability min(1, p_i(d)/q_i(d)) (Leviathan), samples from max(0, p-q) on first rejection,
 *   and samples a bonus from column Pcur[b] when every available draft is accepted. Null
 *   selector_ids/selector_q is the one-hot draft convention: accept iff u < p_i(d) and the
 *   residual excludes d. Greedy mode ignores q. When configs[b].p_less is set, p is the p-less
 *   distribution from sampling.h rather than the top-k/top-p/min-p truncation; selector q is
 *   still the recorded proposal law (one-hot for greedy drafts). The p-less chain uses block
 *   verification (Sun et al. 2024, Algorithm 2) instead of the per-hop test: with p'_i the
 *   p-less law of column i, p_0 = 1, p_i = min(p_{i-1} p'_{i-1}(d)/q_{i-1}(d), 1),
 *   h_i = Z_i/(Z_i + 1 - p_i) with Z_i = sum_x max(p_i p'_i(x) - q_i(x), 0) and h_extent =
 *   p_extent, it accepts tau = max{i : eta_i < h_i} drafts and samples the correction from
 *   max(p_tau p'_tau - q_tau, 0), or the bonus from p'_extent when tau = extent. eta_i uses
 *   purpose kSamplePurposeSpeculativeBlockAccept at the round's first position with sub-key i.
 *   The uniform is half-open [0, 1). Exact ties on its finite lattice no longer license that
 *   prefix as they did with <=; a fixed seed can differ at positive ties as well as at zero.
 *   A one-hot q gives token verification's acceptance length.
 *   Only hop 0 applies the cycle-exit restriction p' of sampling.h (V without a typical exclude,
 *   or Dirac on the runner-up when V is that singleton); typical_exclude is cleared for later
 *   hops because it describes one next-token decision, not a sequence-wide token ban. A
 *   p-less residual whose mass is numerically zero draws from p' rather than re-emitting the
 *   rejected draft. If admitted p' mass is zero, or a residual inverse-CDF with positive mass does
 *   not land on a survivor, the correction is the cycle-exit fallback (runner-up when V is the
 *   excluded singleton, otherwise the packed-column argmax).
 *   RNG domains are the speculative accept/correction/bonus SamplePurpose values and logical
 *   positions derived from the old length.
 *
 * Logical shapes:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B], drafts is
 *   I32 [K,B], logits is BF16 [physical_rows,K+1,B], and current_extents/lengths/anchors/
 *   licensed_counts/accepted are I32 [B]. Optional selector_ids is I32 [C,K,B] and selector_q
 *   is FP32 [C,K,B] with C>=1 (product C=16); both null or both non-null. token_domain is in
 *   [1,physical_rows], K>=1, B>=1, and configs points to a device-resident SamplingConfig[B].
 *   Tensor arguments, configs, and configs[b].token_counts do not overlap except for the
 *   explicitly mutated objects.
 *
 * Numeric:
 *   Sampling filtering, penalties, normalization, and RNG semantics are those of sampling.h.
 *   Each verification column uses its own allowed_token_words slice, including
 *   correction and bonus draws. Tree masks are indexed by node, not traversal depth.
 *   The caller supplies masks for the corresponding verified token histories;
 *   unreachable nodes need not constrain a different history. Every evaluated
 *   column must have at least one eligible token after explicit suppression.
 *   Greedy target_tokens must already be selected using these same masks.
 *
 * Effects:
 *   For each row, let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives
 *   accepted drafts, licensed_tokens[A,b] receives the correction/bonus token, and the remaining
 *   physical slots are zero. licensed_counts[b]=L; accepted[b]=A; anchors[b] becomes the
 *   correction/bonus token; lengths[b]+=L. In sampling mode, each produced token increments
 *   configs[b].token_counts when that pointer is non-null. Greedy mode does not update
 *   token_counts. current_extents and all other inputs remain unchanged. Request statistics are
 *   deliberately outside this Op.
 *
 * Proposal calibration (optional): proposal_calibration is FP32 [G,K,B] with
 *   G = kPLessProposalCalibrationTemperatureCount and requires contiguous selector_ids/selector_q
 *   with C<=32 and a token_domain large enough for the multi-block sampler (the product
 *   vocabulary); otherwise std::invalid_argument. For each row b
 *   that is p-less with draft_temperature T_d > 0 and each drafted hop j < current_extents[b],
 *   proposal_calibration[g,j,b] = sum_c min(p'_j(c), q'_g(c)) over the C selector candidates of hop
 *   j, where p'_j is the p-less target law of column j (typical exclusion at hop 0 only; a Dirac on
 *   the correction fallback when the column has no admitted mass) and q'_g
 *   is the recorded q_j raised to T_d / kPLessProposalCalibrationTemperatures[g] and renormalized
 *   over the candidates: the per-hop acceptance probability the proposal would have had at that
 *   temperature (token verification of the same prefix). Other (g,j,b) entries are -1. It reads
 *   only accept-time statistics and does not change any accept output.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_greedy_drafts_workspace_capacity_bytes().
 */
void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream,
                                      const Tensor* selector_ids   = nullptr,
                                      const Tensor* selector_q     = nullptr,
                                      Tensor* proposal_calibration = nullptr);

/**
 * Op: speculative_accept_tree_drafts
 *
 * Greedy: from packed column 0, walk to the unique child whose token equals the target argmax;
 * otherwise emit that argmax as the correction. Sampling with p_less==0: at node u sample x from
 * the truncated target distribution; if x is a child of u, accept and continue, else emit x as
 * correction (SpecInfer membership). When configs[b].p_less is set, every visited node draws
 * from its own target p-less distribution using that membership rule. Only hop 0 applies the
 * cycle-exit restriction; later hops clear typical_exclude. Walks at most current_extents[b]
 * accepted hops (same budget as chain verify). fold_path lists packed columns of the processed path
 * including the root; accepted_column is the last processed packed index (hidden selector).
 * licensed_tokens are time-ordered accepted child ids plus the correction. accepted is the
 * accepted draft count. Sampling increments configs[b].token_counts for each produced token when
 * that pointer is non-null; greedy does not. Large-vocabulary sampling uses the same
 * partial/group pipeline as chain accept, with a parent-walk penalty overlay at each packed
 * column, then a membership walk over the stored p-less moments.
 *
 * verify_ids/parent_index/fold_path/licensed_tokens are I32 [W,B]. target_tokens is I32 [W,B].
 * logits is BF16 [physical_rows,W,B]. current_extents/valid_columns and the other vectors are
 * I32 [B]. W is the packed verify width in [2,16] (tree-select W=12 is historical). lengths[b] is
 * the pre-round sequence length and is incremented by the produced count; it must not alias the
 * packed-window base used by gqa_kv_compact_path (E+path[i] → E+i).
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_tree_drafts_workspace_capacity_bytes().
 */
void speculative_accept_tree_drafts(const Tensor& target_tokens, const Tensor& logits,
                                    const Tensor& verify_ids, const Tensor& parent_index,
                                    const Tensor& valid_columns, const Tensor& current_extents,
                                    Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                    Tensor& licensed_counts, Tensor& accepted,
                                    Tensor& accepted_column, Tensor& fold_path,
                                    std::int32_t token_domain, const SamplingConfig* configs,
                                    WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: speculative_select_accepted_hidden
 *
 * Math / indexing:
 *   out[:,b] = hidden[:,selectors[b],b].
 *
 * Shape / numeric / effects:
 *   hidden is contiguous BF16 [D,T,B], selectors is contiguous I32 [B] with every value in [0,T),
 *   and out is distinct contiguous BF16 [D,B]. The Op exactly copies BF16 bits, writes all of out,
 *   and uses no workspace or other state.
 */
void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream);

/**
 * Op: speculative_rollback_token_counts
 *
 * Math / indexing:
 *   For each row b with enabled[b] != 0 and each published[b] <= j < produced[b]:
 *     counts[tokens[j,b], lanes[b]] -= 1.
 *   It undoes the token-count increments a speculative round made for tokens it produced but its
 *   caller did not publish. A row with enabled[b] == 0 reads nothing past enabled[b] and writes
 *   nothing.
 *
 * Logical shapes:
 *   tokens is I32 [W,B] with W in [1,32], produced/published/enabled/lanes are I32 [B] with
 *   B >= 1, and counts is I32 [V,L]; all are contiguous. counts does not overlap the inputs.
 *
 * Preconditions (device data, checked on the device for enabled rows):
 *   0 <= published[b] <= produced[b] <= W, 0 <= lanes[b] < L, every undone token is in [0,V),
 *   and no count falls below zero. A violation traps the kernel, which poisons the CUDA context
 *   rather than let a lane's counts diverge from its published history. Enabled rows may share a
 *   lane; the decrements are atomic.
 *
 * Effects:
 *   Exact integer decrements of the selected counts only; every input is unchanged. All
 *   per-round values are device data, so a captured launch replays with new rounds.
 *
 * Workspace:
 *   None.
 */
void speculative_rollback_token_counts(const Tensor& tokens, const Tensor& produced,
                                       const Tensor& published, const Tensor& enabled,
                                       const Tensor& lanes, Tensor& counts, cudaStream_t stream);

/**
 * Op: proposal_remap_token_ids
 *
 * Math / indexing:
 *   proposal_tokens[i]' = id_map[proposal_tokens[i]] for every proposal token.
 *
 * Effects:
 *   Updates the contiguous non-empty I32 proposal_tokens vector in place; every input id is in
 *   [0,count), and id_map is a distinct device I32 array [count]. There is no workspace or other
 *   state side effect.
 */
void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, cudaStream_t stream);

} // namespace ninfer::ops
