#pragma once

#include "core/tensor.h"
#include "ninfer/ops/moe_helper_contract.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

// The RTX 5090 ends of the Qwen3.8-Flash-Next expert-helper split
// (docs/maintainer/qwen3.8-flash-next-expert-helper.md, "Layer dataflow"): moe_expert_partition
// packs the tokens with helper-owned routes for the R9700, moe_experts_local_partial
// (ninfer/ops/moe_experts.h) computes the local share, and moe_expert_partial_join adds the
// helper's FP32 partials and rounds the MoE output once. Prefill has its own pair,
// moe_expert_prefill_routes and moe_expert_prefill_join, without compaction.
//
// Both Ops use a per-layer local-expert bitset local_experts: I32 [16] holding U32 bit patterns,
// bit e % 32 of word e / 32 set when expert e is local (kMoeExpertMaskWords).

/**
 * The expert cache as moe_expert_partition sees one layer of it (ninfer/ops/moe_expert_cache.h):
 * expert_ptr and host_ptr I64 [512], the layer's columns of the cache's tables, and activity I32
 * [2], the cache's MoeMirrorState::activity. All three are read only, on the device.
 */
struct MoePartitionMirrors {
    Tensor expert_ptr;
    Tensor host_ptr;
    Tensor activity;
};

/**
 * Op: moe_expert_partition
 *
 * The layer's local experts L are S = {e : local_experts bit e set} without mirrors, and with
 * mirrors S united with {e : expert_ptr[e] != host_ptr[e]}, the experts resident in an RTX 5090
 * slot: a resident helper-owned expert is a mirror of the helper's record (MoeMirrorState), so its
 * routes run locally. While activity[kMoeMirrorSlots] is 0 no slot holds a mirror, so L = S and the
 * Op reads neither table column: the static split for one extra word read, so a cache that holds no
 * mirror pays nothing for being able to. routed_local receives L as a bitset (bit e % 32 of word e
 * / 32), the local set moe_experts_local_partial then computes. With H the experts outside L, token
 * t participates when one of its route entries expert_ids[j,t] is in H. The N participating tokens,
 * in ascending t, get compact rows 0..N-1:
 *
 *   routed_local[w]         = the U32 word w of L
 *   compact_map[t]          = the compact row of t, or -1 when t does not participate
 *   compact_count[0]        = N
 *   compact_x[:,r]          = x[:,t]                                  (r = compact_map[t] >= 0)
 *   compact_ids[j,r]        = expert_ids[j,t] when it is in H, else kMoeHelperInactiveExpert
 *   compact_weights[j,r]    = route_weights[j,t] when expert_ids[j,t] is in H, else 0
 *
 * Route-slot order j and the weights are unchanged (no renormalization). Columns r >= N of the
 * compact outputs are not written. The exact copy is the Op's semantics; its oracle is exact.
 * The three compact outputs are caller-owned stable CUDA VRAM panels, not mapped mailbox planes.
 * In the helper schedule core/expert_mailbox.h copies their populated prefixes into the mapped
 * request only after claiming its writer guard, then fences and release-publishes the header.
 * The helper side passes the imported id and weight planes to moe_helper_experts as its routes.
 * The compact map stays on CUDA; no separate per-token helper mask is produced or needed.
 *
 * Shapes: x BF16 [2560,T]; expert_ids I32 [10,T] with ids in [0,512) (moe_route's output; an id
 * outside is clamped into [0,512), the Op then reads only documented buffers); route_weights FP32
 * [10,T]; local_experts I32 [16]; mirrors null or as MoePartitionMirrors; routed_local I32 [16];
 * compact_map I32 [T]; compact_count I32 [1] (a U32 count consumers may read as such); compact_x
 * BF16 [2560,C], compact_ids I32 [10,C] and compact_weights FP32 [10,C] for a capacity C >= T; 1 <=
 * T <= kMoeHelperMaxTokens. All are contiguous and 16-byte aligned (the activity 4-byte aligned);
 * every output is disjoint from every input and from the other outputs.
 *
 * Residency: activity[kMoeMirrorSlots] is 0 only when no expert outside S is resident (the cache
 * keeps that count exact, MoeMirrorState). The schedule must not make a routed expert of this layer
 * leave or enter L between this call and the layer's moe_experts_local_partial, which uses
 * routed_local. The Flash-Next schedule guarantees it: refill and KV reclaims add or remove mirrors
 * only at settled round boundaries, the layer's admit never evicts the slot of an expert its call
 * routes (eligible or mirror), and a record admit adds is local already. An unrouted expert of
 * routed_local that admit evicts is read by nobody.
 *
 * Execution: one CTA of 256 threads on `stream`, asynchronous, no host synchronization or
 * workspace; inputs (including local_experts, the tables and the activity) are read on the device,
 * so a captured graph stays valid while their contents change. The outputs are complete in stream
 * order; publishing them to the helper (and the fences that requires) belongs to the transport.
 * Invalid shapes, dtypes, alignment or aliasing throw std::invalid_argument before any work is
 * queued.
 */
void moe_expert_partition(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                          const Tensor& local_experts, const MoePartitionMirrors* mirrors,
                          Tensor& routed_local, Tensor& compact_map, Tensor& compact_count,
                          Tensor& compact_x, Tensor& compact_ids, Tensor& compact_weights,
                          cudaStream_t stream);

/**
 * Op: moe_expert_partial_join
 *
 *   y[:,t] = BF16(partial[:,t] + helper[:,compact_map[t]])   when compact_map[t] >= 0
 *   y[:,t] = BF16(partial[:,t])                               otherwise
 *
 * where the sum is one FP32 addition and BF16 rounds to nearest even: the MoE output's single
 * rounding (moe_experts_local_partial and moe_helper_experts' FP32 partials enter unrounded). A
 * token that does not participate reads no helper row, so a round with N = 0 never reads helper.
 *
 * Shapes: partial FP32 [2560,T]; compact_map I32 [T] from moe_expert_partition of the same T
 * (values in [-1, N)); helper FP32 [2560,C] with C >= T, whose columns [0,N) hold the helper's
 * outputs (other columns are not read); y BF16 [2560,T]; 1 <= T <= kMoeHelperMaxTokens. All are
 * contiguous and 16-byte aligned; y is disjoint from every input. A compact_map value outside
 * [-1, C) is a precondition violation (it is clamped into [-1, C), so the Op still reads only
 * documented buffers).
 *
 * Execution: asynchronous on `stream`, no workspace, graph-capturable. Invalid shapes, dtypes,
 * alignment or aliasing throw std::invalid_argument before any work is queued.
 */
void moe_expert_partial_join(const Tensor& partial, const Tensor& compact_map, const Tensor& helper,
                             Tensor& y, cudaStream_t stream);

/**
 * Op: moe_expert_prefill_routes
 *
 * The helper's route entries of a prefill sub-chunk, for every token (a sub-chunk sends all of
 * its tokens: nearly every token has a helper-owned route, so compaction would save no bytes).
 * With H the experts whose local_experts bit is clear, for each token t and slot j:
 *
 *   (helper_ids[j,t], helper_weights[j,t]) = (expert_ids[j,t], route_weights[j,t])  when
 *                                            expert_ids[j,t] is in H
 *   (helper_ids[j,t], helper_weights[j,t]) = (kMoeHelperInactiveExpert, +0)          otherwise
 *
 * The two outputs are the expert and weight planes moe_helper_experts takes as its routes
 * (MoeHelperRoutes, ninfer/ops/moe_helper_experts.h). Slot order and weight bits are unchanged.
 * The copy is exact; its oracle is exact.
 *
 * Shapes: expert_ids I32 [10,T] with ids in [0,512) (an id outside is clamped, so the Op reads
 * only documented buffers); route_weights FP32 [10,T]; local_experts I32 [16]; helper_ids I32
 * [10,T]; helper_weights FP32 [10,T]; 1 <= T <= kMoeMaxTokens. All are contiguous and 16-byte
 * aligned; each output is disjoint from every input and from the other output. Asynchronous on
 * `stream`, one thread per entry, graph-capturable, no workspace; inputs are read on the device.
 * Invalid shapes, dtypes, alignment or aliasing throw std::invalid_argument before any work is
 * queued.
 */
void moe_expert_prefill_routes(const Tensor& expert_ids, const Tensor& route_weights,
                               const Tensor& local_experts, Tensor& helper_ids,
                               Tensor& helper_weights, cudaStream_t stream);

/**
 * Op: moe_expert_prefill_join
 *
 *   y[:,t] = BF16(partial[:,t] + float(helper[:,t]))
 *
 * for every token t: one FP32 addition of the 5090's unrounded local partial and the helper's
 * BF16 partial, rounded once to BF16. A token without helper-owned routes has an all-zero helper
 * row (moe_helper_experts writes exact zeros for it), so it equals BF16(partial). The BF16 helper
 * partial is the prefill return's declared implementation profile (one extra BF16 rounding of the
 * helper's FP32 sum before this addition). As in moe_expert_partial_join, the sum is one FP32
 * addition and BF16 rounds to nearest even, so the result is exact for given operands and its
 * oracle is exact.
 *
 * Shapes: partial FP32 [2560,T]; helper BF16 [2560,T]; y BF16 [2560,T]; 1 <= T <= kMoeMaxTokens.
 * All are contiguous and 16-byte aligned; y is disjoint from both inputs. Asynchronous on
 * `stream`, one thread per eight elements, graph-capturable, no workspace. Invalid shapes, dtypes,
 * alignment or aliasing throw std::invalid_argument before any work is queued.
 */
void moe_expert_prefill_join(const Tensor& partial, const Tensor& helper, Tensor& y,
                             cudaStream_t stream);

} // namespace ninfer::ops
