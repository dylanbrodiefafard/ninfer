#pragma once

#include "core/expert_mailbox_protocol.h"
#include "core/tensor.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/iq_expert_record.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// The RTX 5090 ends of the DeepSeek-V4.1-Flash expert-helper split (plan section 4.5): for a
// decode or verification round iq_expert_partition packs the tokens with helper-owned routes into
// the helper's operand planes (ninfer/ops/iq_clamped_experts_helper.h: IqHelperActivations and
// IqHelperRoutes), and iq_clamped_experts with the same local-expert bitset computes the local
// share; a prefill sub-chunk sends every token, with iq_expert_prefill_routes masking its route
// entries and iq_expert_prefill_activation laying out its activation. The BF16 helper partials
// join the local output in mhc_write. Partitioning uses a per-layer local_experts bitset: I32 [6]
// holding U32 bit patterns, bit e % 32 of word e / 32 set when expert e is local.

// The compact operands of a decode or verification round fit one mailbox packet.
inline constexpr auto kIqPartitionMaxTokens = static_cast<std::int32_t>(kExpertMailboxMaxTokens);

// Expert id of a compact route entry the helper does not own (iq_clamped_experts_helper's
// inactive id).
inline constexpr std::int32_t kIqPartitionInactiveExpert = -1;

/**
 * Op: iq_expert_partition
 *
 * With L the experts whose local_experts bit is set and H the others, token t participates when
 * one of its route entries expert_ids[j,t] is in H. The N participating tokens, in ascending t,
 * get compact rows 0..N-1:
 *
 *   routed_local[w]         = local_experts[w]
 *   compact_map[t]          = the compact row of t, or -1 when t does not participate
 *   compact_count[0]        = N
 *   compact_codes[k,r]      = x codes[k,t]                       (r = compact_map[t] >= 0)
 *   compact_scales[g,r]     = x scale[g,t]                       (g = k / 32 in [0,160))
 *   compact_ids[j,r]        = expert_ids[j,t] when it is in H, else kIqPartitionInactiveExpert
 *   compact_weights[j,r]    = route_weights[j,t] when expert_ids[j,t] is in H, else +0
 *
 * so compact_codes and compact_scales are the helper's row-major A8 planes (5120 codes and 160
 * FP32 scales per column) of the same represented x. Route-slot order and the weight bits are
 * unchanged. Columns r >= N of the compact outputs are not written. The copy is the Op's
 * semantics; its oracle is exact.
 *
 * Shapes: x an I8G32 activation [5120,T] (ninfer/ops/i8g32_activation.h); expert_ids I32 [6,T]
 * with ids in [0,192) (an id outside is clamped into it, so the Op reads only documented
 * buffers); route_weights FP32 [6,T]; local_experts and routed_local I32 [6]; compact_map I32
 * [T]; compact_count I32 [1] (a U32 count consumers may read as such); compact_codes I8 [5120,C],
 * compact_scales FP32 [160,C], compact_ids I32 [6,C] and compact_weights FP32 [6,C] for a
 * capacity C >= T; 1 <= T <= kIqPartitionMaxTokens. The plain tensors are contiguous and 16-byte
 * aligned; every output is disjoint from every input and from the other outputs.
 *
 * Execution: one CTA of 256 threads on `stream`, asynchronous, no host synchronization or
 * workspace; inputs are read on the device, so a captured graph stays valid while their contents
 * change. Publishing the outputs to the helper belongs to the transport. Invalid shapes, dtypes,
 * alignment or aliasing throw std::invalid_argument before any work is queued.
 */
void iq_expert_partition(const I8G32Activation& x, const Tensor& expert_ids,
                         const Tensor& route_weights, const Tensor& local_experts,
                         Tensor& routed_local, Tensor& compact_map, Tensor& compact_count,
                         Tensor& compact_codes, Tensor& compact_scales, Tensor& compact_ids,
                         Tensor& compact_weights, cudaStream_t stream);

/**
 * Op: iq_expert_prefill_routes
 *
 * The helper's route entries of a prefill sub-chunk, for every token. With H the experts whose
 * local_experts bit is clear, for each token t and slot j:
 *
 *   (helper_ids[j,t], helper_weights[j,t]) = (expert_ids[j,t], route_weights[j,t])  when
 *                                            expert_ids[j,t] is in H
 *   (helper_ids[j,t], helper_weights[j,t]) = (kIqPartitionInactiveExpert, +0)       otherwise
 *
 * Slot order and weight bits are unchanged; the copy is exact and its oracle is exact.
 *
 * Shapes: expert_ids I32 [6,T] with ids in [0,192) (an id outside is clamped); route_weights
 * FP32 [6,T]; local_experts I32 [6]; helper_ids I32 [6,T]; helper_weights FP32 [6,T]; 1 <= T <=
 * 4096. All are contiguous and 16-byte aligned; each output is disjoint from every input and from
 * the other output. Asynchronous on `stream`, one thread per entry, graph-capturable, no
 * workspace. Invalid shapes, dtypes, alignment or aliasing throw std::invalid_argument before any
 * work is queued.
 */
void iq_expert_prefill_routes(const Tensor& expert_ids, const Tensor& route_weights,
                              const Tensor& local_experts, Tensor& helper_ids,
                              Tensor& helper_weights, cudaStream_t stream);

/**
 * Op: iq_expert_prefill_activation
 *
 * The helper's A8 activation planes of a prefill sub-chunk, for every token: with x an I8G32
 * activation [5120,T],
 *
 *   codes[k,t]   = x codes[k,t]          (k in [0,5120))
 *   scales[g,t]  = x scale[g,t]          (g in [0,160))
 *
 * so codes and scales are the row-major IqHelperActivations planes (5120 int8 codes and 160 FP32
 * scales per token) of the same represented x. The copy is exact and its oracle is exact.
 *
 * Shapes: codes I8 [5120,T] and scales FP32 [160,T], contiguous and 16-byte aligned, disjoint
 * from x and from each other; 1 <= T <= 4096. Asynchronous on `stream`, graph-capturable, no
 * workspace. Invalid shapes, dtypes, alignment or aliasing throw std::invalid_argument before any
 * work is queued.
 */
void iq_expert_prefill_activation(const I8G32Activation& x, Tensor& codes, Tensor& scales,
                                  cudaStream_t stream);

/**
 * Op: iq_expert_route_counts
 *
 * The routed-set lookups of one decode or verification forward, the signal of adaptive expert
 * residency (plans/deepseek-v4.1-flash.md Section 4.5): a record read once per layer call however
 * many columns route to it. For each layer l in [0, L) and expert e in [0, 192):
 *
 *   counts[e,l] += 1    when some j in [0,6) and t in [0,T) have expert_ids[j,t,l] == e
 *
 * and counts[e,l] is unchanged otherwise (an id outside [0,192) is clamped into it, so the Op
 * reads and writes only its documented buffers). The update is integer and its oracle is exact.
 *
 * Shapes: expert_ids I32 [6,T,L]: each layer's route ids [6,T] contiguous (nb[0] = 4, nb[1] = 24)
 * at a layer stride nb[2] of at least 24 T bytes and a multiple of 4; counts I64 [192,L],
 * contiguous and 16-byte aligned, disjoint from expert_ids; 1 <= T <= kIqExpertsMaxTokens and
 * 1 <= L <= 64.
 *
 * Execution: L CTAs of 256 threads on `stream` (CTA l owns layer l: its threads mark the routed
 * experts in a shared bitset with atomic ORs, then the threads of the set bits add one to their
 * counts, so no two threads write one count), asynchronous, no workspace, graph-capturable: the
 * ids are read on the device. Invalid shapes, strides, dtypes, alignment or aliasing throw
 * std::invalid_argument before any work is queued.
 */
void iq_expert_route_counts(const Tensor& expert_ids, Tensor& counts, cudaStream_t stream);

} // namespace ninfer::ops
