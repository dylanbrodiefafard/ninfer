#pragma once

#include "core/tensor.h"
#include "ninfer/ops/moe_helper_contract.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::ops {

// The RTX 5090 ends of the expert-helper split at the two geometries that have one, Flash-Next
// (H = 2560) and Nano (H = 768), whose hidden width H selects the geometry. Both route ten of 512
// experts per token.
//
// Flash-Next (docs/maintainer/qwen3.8-flash-next-expert-helper.md, "Layer dataflow"):
// moe_expert_partition packs the tokens with helper-owned routes for the R9700,
// moe_experts_local_partial (ninfer/ops/moe_experts.h) computes the local share, and
// hyper_connection_inject_joined adds the helper's partials before injecting the BF16 MoE output.
// Prefill has its own pair, moe_expert_prefill_routes and moe_expert_prefill_join, without
// compaction.
//
// Nano takes the same partition, prefill routes and local partial, and joins the FP32 partials of
// one or more helpers with moe_expert_join in decode and prefill. With several helpers, each has
// its own partition (or prefill routes) call, whose local_experts is the complement of the experts
// that helper computes, so every helper receives exactly its own routes.
//
// The partition and the prefill routes use a per-layer local-expert bitset local_experts: I32 [16]
// holding U32 bit patterns, bit e % 32 of word e / 32 set when expert e is local
// (kMoeExpertMaskWords).

/**
 * The expert cache as moe_expert_partition sees one layer of it (ninfer/ops/moe_expert_cache.h):
 * expert_ptr and host_ptr I64 [512], the layer's columns of the cache's tables, and activity I32
 * [3], the cache's MoeMirrorState::activity; and side I32 [1], the MoeMirrorSide word that decides
 * where the round's mirrored routes run. All four are read only, on the device.
 */
struct MoePartitionMirrors {
    Tensor expert_ptr;
    Tensor host_ptr;
    Tensor activity;
    Tensor side;
};

/**
 * Op: moe_expert_partition
 *
 * The layer's local experts L are S = {e : local_experts bit e set} without mirrors, and with
 * mirrors and side[0] == MoeMirrorSide::Primary, S united with {e : expert_ptr[e] !=
 * host_ptr[e]}, the experts resident in an RTX 5090 slot: a resident helper-owned expert is a
 * mirror of the helper's record (MoeMirrorState), so its routes run locally. With any other side
 * word (MoeMirrorSide::Helper0) L = S: the mirrored routes run on the helper, which holds every
 * master copy, and the Op reads neither the activity nor the table columns. While
 * activity[kMoeMirrorSlots] is 0 no slot holds a mirror, so L = S and the Op reads neither table
 * column: the static split for two extra word reads, so a cache that holds no mirror pays nothing
 * for being able to. routed_local receives L as a bitset (bit e % 32 of word e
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
 * Shapes: x BF16 [H,T], H = 2560 or 768; expert_ids I32 [10,T] with ids in [0,512) (moe_route's
 * output; an id outside is clamped into [0,512), the Op then reads only documented buffers);
 * route_weights FP32 [10,T]; local_experts I32 [16]; mirrors null or as MoePartitionMirrors;
 * routed_local I32 [16]; compact_map I32 [T]; compact_count I32 [1] (a U32 count consumers may read
 * as such); compact_x BF16 [H,C], compact_ids I32 [10,C] and compact_weights FP32 [10,C] for a
 * capacity C >= T; 1 <= T <= kMoeHelperMaxTokens. All are contiguous and 16-byte aligned (the
 * activity and the side 4-byte aligned); every output is disjoint from every input and from the
 * other outputs.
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
 * workspace; inputs (including local_experts, the tables, the activity and the side) are read on
 * the device, so a captured graph stays valid while their contents change. The outputs are
 * complete in stream order; publishing them to the helper (and the fences that requires) belongs
 * to the transport.
 * Invalid shapes, dtypes, alignment or aliasing throw std::invalid_argument before any work is
 * queued.
 */
void moe_expert_partition(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                          const Tensor& local_experts, const MoePartitionMirrors* mirrors,
                          Tensor& routed_local, Tensor& compact_map, Tensor& compact_count,
                          Tensor& compact_x, Tensor& compact_ids, Tensor& compact_weights,
                          cudaStream_t stream);

// A Nano decode/verification destination. These are CUDA tensors: elsewhere I32 [16], map
// and source I32 [T], count I32 [1], ids I32 [10,T], weights FP32 [10,T].
struct MoePairedPartitionPanel {
    Tensor elsewhere;
    Tensor map;
    Tensor count;
    Tensor source;
    Tensor ids;
    Tensor weights;
};

/**
 * Packs two independent Nano packets from aligned contiguous I32 ids and FP32 weights [10,T],
 * 1 <= T <= 48. A clear bit of elsewhere sends a route, including a zero-weight slot. Each
 * panel matches moe_expert_partition without mirrors (the complements already encode mirror
 * selections), except that source[r] is the original column for compact row r instead of a
 * copy of its activation row. For r >= count, source is -1 and metadata is not written.
 * All tensors must be 16-byte aligned; outputs must be disjoint from all other tensors. Caller
 * owns them through completion on stream. Invalid arguments throw before queuing work.
 */
void moe_expert_partition_paired(const Tensor& ids, const Tensor& weights,
                                 const std::array<MoePairedPartitionPanel, 2>& panels,
                                 cudaStream_t stream);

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
 * helper's FP32 sum before this addition). The sum is one FP32 addition and BF16 rounds to
 * nearest even, so the result is exact for given operands and its oracle is exact.
 *
 * Shapes: partial FP32 [2560,T]; helper BF16 [2560,T]; y BF16 [2560,T]; 1 <= T <= kMoeMaxTokens.
 * All are contiguous and 16-byte aligned; y is disjoint from both inputs. Asynchronous on
 * `stream`, one thread per eight elements, graph-capturable, no workspace. Invalid shapes, dtypes,
 * alignment or aliasing throw std::invalid_argument before any work is queued.
 */
void moe_expert_prefill_join(const Tensor& partial, const Tensor& helper, Tensor& y,
                             cudaStream_t stream);

// The most helpers one moe_expert_join adds.
inline constexpr std::int32_t kMoeJoinMaxHelpers = 2;

/**
 * One helper's partial sums as moe_expert_join reads them: sums FP32 [768,C] and column_of_token
 * I32 [T], the helper's compact_map (moe_expert_partition), or empty (null data) when token t's sum
 * is column t (prefill, whose requests are not compacted).
 */
struct MoeHelperPartial {
    Tensor sums;
    Tensor column_of_token;
};

/**
 * Op: moe_expert_join
 *
 * The routed experts' sum over both cards and its RMSNorm. With c_h(t) = column_of_token_h[t], or t
 * without a map:
 *
 *   m[:,t] = BF16(partial[:,t] + sum_h sums_h[:, c_h(t)])        over the helpers with c_h(t) >= 0
 *   y[:,t] = m[:,t] * norm / sqrt((1/768) sum_d m[d,t]^2 + eps)
 *
 * The FP32 additions run in the order of `helpers`, starting from the 5090's unrounded local
 * partial, and the sum is rounded once to BF16 (nearest even), so m is exact for given operands. y
 * has the bits that ops::rmsnorm gives for m, and that Op's criterion. A token no helper serves has
 * m = BF16(partial[:,t]), and columns that no token names are not read, so they may hold anything.
 *
 * nonfinite[h] becomes 1 when a sum read from helper h is infinite or NaN, and otherwise keeps its
 * value: over the calls of a round it says whether any helper sent such a sum, which finite inputs
 * never produce. Helpers beyond the given ones and the local partial are not judged.
 *
 * Shapes, at the Nano geometry only: partial FP32 [768,T]; one to kMoeJoinMaxHelpers helpers, each
 * with sums FP32 [768,C], C >= T, and a map with entries in [-1,C) (a larger entry is clamped to
 * C-1, so the Op reads only its operands); norm BF16 [768], the plain weight; eps positive and
 * finite; y BF16 [768,T]; 1 <= T <= kMoeMaxTokens. All are
 * contiguous, 16-byte aligned device memory, and y is disjoint from every input. nonfinite I32
 * [kMoeJoinMaxHelpers], 16-byte aligned and disjoint from everything else, may be mapped host
 * memory, since it is written only for such a sum. The sums must be
 * complete in stream order; the Op does not wait for a helper and does not read a mailbox.
 * Asynchronous on `stream`, one CTA per token, graph-capturable (the maps and sums are read on the
 * device), no workspace. Invalid shapes, dtypes, alignment, aliasing or helper counts
 * throw std::invalid_argument before any work is queued.
 */
void moe_expert_join(const Tensor& partial, std::span<const MoeHelperPartial> helpers,
                     const Tensor& norm, float eps, Tensor& y, Tensor& nonfinite,
                     cudaStream_t stream);

} // namespace ninfer::ops
