#pragma once

#include "core/expert_mailbox_protocol.h"
#include "core/tensor.h"
#include "ninfer/ops/expert_route.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/iq_expert_record.h"
#include "ninfer/ops/partial_check.h"

#include <cuda_runtime.h> // cudaStream_t

#include <array>
#include <cstdint>
#include <variant>

namespace ninfer {
struct ExpertMailboxView;
}

namespace ninfer::ops {

// The RTX 5090 ends of the DeepSeek-V4.1-Flash expert-helper split (plan section 4.5): for a
// decode or verification round iq_expert_partition packs the tokens with helper-owned routes into
// the helper's operand planes (ninfer/ops/iq_clamped_experts_helper.h: IqHelperActivations and
// IqHelperRoutes), and iq_clamped_experts computes the local share using the primary ownership
// mask. For each prefill request, iq_expert_prefill_routes masks the routes of every token and
// iq_expert_prefill_activation lays out their activations. A pair skips layers a helper does not
// own any records in. The last helper's BF16 partials join the local output in mhc_write; with a
// pair, iq_expert_join first adds the other helper's partials to the local share.
// `local_experts` is a per-layer exclusion mask for the receiving helper: I32 [10] holding U32
// bit patterns, with bit e % 32 of word e / 32 set when expert e is owned by the primary or the
// other helper. With one helper this is also the primary ownership mask.

// The compact operands of a decode or verification round fit one mailbox packet.
inline constexpr auto kIqPartitionMaxTokens = static_cast<std::int32_t>(kExpertMailboxMaxTokens);
// The fused selector merges one column per warp on each of the two publishing CTAs.
inline constexpr std::int32_t kIqPairRouteMaxTokens = 8;

// Pad each bit plane independently to keep its base 16-byte aligned.
inline constexpr std::int32_t kIqPairMaskStrideWords   = (kIqExpertsPerLayer / 32 + 3) / 4 * 4;
inline constexpr std::int32_t kIqPairPrimaryCopyPlane  = 4;
inline constexpr std::int32_t kIqPairHostOwnerPlane    = 5;
inline constexpr std::int32_t kIqPairEligibilityPlanes = 6;
inline constexpr std::int32_t kIqPairPartitionPlanes   = 3;
inline constexpr std::uint32_t kIqPairMaxColumnNs      = 16'000;
// Upper bound for both one record's read and one side's fixed service cost, in ns.
inline constexpr std::uint32_t kIqPairMaxServiceNs = 1'000'000;

struct IqPairRoundCost {
    struct Side {
        std::uint32_t record_ns;
        std::uint32_t column_ns;
        std::uint32_t fixed_ns;
    };

    Side primary, hot, cold;
    std::uint32_t host_extra_record_ns = 0;

    // Mixed decomp only: immutable device U32 [320][3] of distinct-record read costs
    // (Primary, Hot, Cold). Mixed uses the same wire/first-packet terms but charges
    // launch_ns on every side even when its compact packet is empty. No mapped host tail.
    const std::uint32_t* mixed_record_ns = nullptr;
    std::uint32_t launch_ns[3]{};
};

/**
 * Select a single side for every expert in a decode/verify layer with one or two helper banks.
 * `expert_ids`: aligned I32 [6,T], 1 <= T <= 128; IDs are clamped to [0,319] except
 * kInactiveExpertRoute, which is skipped. `eligibility`: aligned I32 [12,6], U32 bit planes for Hot
 * owner, Cold owner, Hot copy, Cold copy, Primary copy and mapped host owner. The owner planes are
 * disjoint; records on the host execute on the primary, as do experts in none of the owner planes.
 * A copy cannot also be the durable owner or copy a mapped host record. A record may be eligible on
 * all three devices. Clear all Cold bits with one helper. Consider the durable assignment and every
 * directed prefix of the distinct active mirrored experts of one source device toward one
 * destination. Rank once per direction by (added destination packet columns * destination column_ns
 * - removed source packet columns
 * * source column_ns, expert ID), evaluating each move alone against the durable assignment.
 * Walk the prefixes without rescanning routes and score their exact record and packet widths.
 * Cost is the maximum of P/H1/H2: P pays fixed + reads + both links' columns at P's rate,
 * plus host_extra_record_ns per distinct mapped record; a helper pays reads, its columns and
 * fixed cost iff reached. Retain the durable assignment unless strictly improved. Ties visit
 * Hot to Cold, Cold to Hot, Hot to Primary, Cold to Primary, Primary to Hot, Primary to Cold;
 * within a direction prefer the shortest prefix. A layer uses at most one direction.
 *
 * `partition`: aligned I32 [12,3], bit planes for primary inclusion, Hot exclusion and Cold
 * exclusion, padding zero. That vector drives all local work, packets and column presence.
 * Costs are integer ns: column costs in [1,kIqPairMaxColumnNs], record costs in
 * [1,kIqPairMaxServiceNs], fixed costs and the host surcharge in [0,kIqPairMaxServiceNs]. All
 * views are contiguous and the
 * output is disjoint from both inputs. Asynchronous and graph-capturable; invalid host arguments
 * throw std::invalid_argument before enqueue. Eligibility invariants are the caller's contract.
 */
void iq_pair_round_partition(const Tensor& expert_ids, const Tensor& eligibility,
                             const IqPairRoundCost& cost, Tensor& partition, cudaStream_t stream);

// Two independent primary-ring mailboxes in Hot, Cold order. Each bank borrows a CUDA alias
// and stream-owned VRAM for a compact map of T I32 entries and one U32 count. The maps and counts
// are disjoint, stay live through acquire, and are rewritten by each layer in stream order.
struct IqPairMailboxBank {
    const ExpertMailboxView& view;
    std::int32_t* map;
    std::uint32_t* count;
};

using IqPairMailbox = std::array<IqPairMailboxBank, 2>;

struct IqPairDurableMasks {
    std::array<Tensor, 2> excluded;
};

struct IqPairMirrorDispatch {
    Tensor eligibility;
    IqPairRoundCost cost;
    Tensor primary;
};

using IqPairMailboxDispatch = std::variant<IqPairDurableMasks, IqPairMirrorDispatch>;

// One graph-capturable launch selects the round assignment (when dispatching mirrors) and
// publishes both compact A8 requests directly into their mapped slots. Stable compact order,
// route bits, SKIP and wire-guard behavior match iq_expert_partition + mailbox publication.
// Eligibility/costs follow iq_pair_round_partition; `primary` receives its ten inclusion words.
// With a durable assignment the exclusion masks are I32 [10] and no primary mask is written.
// Both banks have the IQ layout and capacity >= T, 1 <= T <= 128. The caller owns the mailbox
// aliases and keeps all data live and inputs/outputs disjoint until stream work is done. Host
// shape violations throw std::invalid_argument before enqueue; wire errors latch per bank.
void iq_pair_mailbox_publish(const I8G32Activation& x, const Tensor& expert_ids,
                             const Tensor& route_weights, const IqPairMailboxDispatch& dispatch,
                             const IqPairMailbox& banks, std::uint32_t layer, cudaStream_t stream);

// Selects the ordered top six as sqrt_softplus_route, writes I32 ids and FP32 weights [6,T],
// and partitions and publishes them as iq_pair_mailbox_publish, all in one capturable launch.
// FP32 logits [S,T] and bias [S] are contiguous and 16-byte aligned, 1 <= T <= 8.
// S is 192, 224 or 320; only rows below true_width (S if omitted) participate.
// Finite logits, bias and route_scale are required for numerical results, as in the standalone
// Op. NaN ranks sort below -infinity, then ties favor the lower expert ID. Weights use the
// ordered FP32 sum of unbiased scores. Both outputs are disjoint from other operands and slots.
// Mailbox geometry, lifetimes and errors follow iq_pair_mailbox_publish.
void iq_pair_route_publish(const I8G32Activation& x, const Tensor& logits, const Tensor& bias,
                           float route_scale, Tensor& expert_ids, Tensor& route_weights,
                           const IqPairMailboxDispatch& dispatch, const IqPairMailbox& banks,
                           std::uint32_t layer, cudaStream_t stream, std::int32_t true_width = 0);

// After local work, one capturable launch consumes the matching BF16 responses directly from
// the aliases and updates aligned FP32 y [5120,T] (disjoint from both banks). Each present add
// rounds in FP32, Hot then Cold; absent columns are not added. Uses the maps/counts from the
// publication for this layer. Failure drains without reading that bank's payload; no partial
// output is licensed on failure. Host errors and buffer lifetimes follow publication.
// checks[b] classifies the values added from bank b (partial_check.h).
void iq_pair_mailbox_acquire_join(const IqPairMailbox& banks, std::uint32_t layer, Tensor& y,
                                  cudaStream_t stream,
                                  const std::array<PartialCheck, 2>& checks = {});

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
 *   compact_ids[j,r]        = expert_ids[j,t] when it is in H, else kInactiveExpertRoute
 *   compact_weights[j,r]    = route_weights[j,t] when expert_ids[j,t] is in H, else +0
 *
 * so compact_codes and compact_scales are the helper's row-major A8 planes (5120 codes and 160
 * FP32 scales per column) of the same represented x. Route-slot order and the weight bits are
 * unchanged. Columns r >= N of the compact outputs are not written. The copy is the Op's
 * semantics; its oracle is exact.
 *
 * Shapes: x an I8G32 activation [5120,T] (ninfer/ops/i8g32_activation.h); expert_ids I32 [6,T]
 * with ids in [0,320) or kInactiveExpertRoute (names no expert; other ids are clamped into
 * [0,320)); route_weights FP32 [6,T]; local_experts and routed_local I32 [10]; compact_map I32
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
 *   (helper_ids[j,t], helper_weights[j,t]) = (kInactiveExpertRoute, +0)       otherwise
 *
 * Slot order and weight bits are unchanged. When `column_map` is supplied, map[t] is t if any
 * route of t went to the helper and -1 otherwise. Both results are exact.
 *
 * Shapes: expert_ids I32 [6,T], with the same id rules as iq_expert_partition; route_weights
 * FP32 [6,T]; local_experts I32 [10]; helper_ids I32 [6,T]; helper_weights FP32 [6,T]; 1 <= T <=
 * 4096; optional column_map I32 [T]. All are contiguous and 16-byte aligned; outputs are mutually
 * disjoint and disjoint from inputs. Asynchronous on `stream`, graph-capturable, no workspace.
 * Invalid shapes, dtypes, alignment or aliasing throw std::invalid_argument before any work is
 * queued.
 */
void iq_expert_prefill_routes(const Tensor& expert_ids, const Tensor& route_weights,
                              const Tensor& local_experts, Tensor& helper_ids,
                              Tensor& helper_weights, cudaStream_t stream,
                              Tensor* column_map = nullptr);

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
 * Op: iq_expert_join
 *
 * Adds the helper's BF16 partials into the RTX 5090's FP32 expert output. For each token t and
 * hidden row d, with c = clamp(compact_map[t], -1, C - 1) (c = t without a map):
 *
 *   y[d,t] = y[d,t] + FP32(remote[d,c])     when c >= 0
 *   y[d,t] unchanged                        when c == -1 (no read of remote)
 *
 * The widening is exact and the sum is one IEEE FP32 addition (round to nearest even), so the
 * oracle is exact: the FP32 sum of the two represented values.
 *
 * Shapes: y FP32 [5120,T], remote BF16 [5120,C] and compact_map null (then C >= T) or I32 [T];
 * 1 <= T <= 4096. All contiguous and 16-byte aligned; y is disjoint from remote and the map.
 * Only a pair uses it, for the first helper's partials (the last helper's join in mhc_write): a
 * decode or verification round passes that helper's compact_map and the remote panel its mailbox
 * acquire landed (rows past the compact count are not read, since no map entry names them), and
 * prefill passes that helper's column_map from iq_expert_prefill_routes. Asynchronous on `stream`,
 * graph-capturable, no workspace; invalid arguments throw std::invalid_argument before any work is
 * queued. `check` classifies the values added (partial_check.h).
 */
void iq_expert_join(const Tensor& remote, const Tensor* compact_map, Tensor& y, cudaStream_t stream,
                    const PartialCheck& check = {});

/**
 * Op: iq_expert_route_counts
 *
 * The routed-set demand of one decode or verification forward, the signal of adaptive expert
 * residency (plans/deepseek-v4.1-flash.md Section 4.5). Counts one lookup per distinct routed
 * record, irrespective of assignment count or physical reads. For each layer l in [0, L) and
 * expert e in [0, 320):
 *
 *   counts[e,l] += 1    when some j in [0,6) and t in [0,T) have expert_ids[j,t,l] == e
 *
 * and counts[e,l] is unchanged otherwise. Inactive slots do not count; other out-of-range ids
 * are clamped as in iq_expert_partition. The update is integer and its oracle is exact.
 *
 * Shapes: expert_ids I32 [6,T,L]: each layer's route ids [6,T] contiguous (nb[0] = 4, nb[1] = 24)
 * at a layer stride nb[2] of at least 24 T bytes and a multiple of 4; counts I64 [192,L] or
 * [224,L] or [320,L], contiguous and 16-byte aligned, disjoint from expert_ids; 1 <= T <=
 * kIqExpertsMaxTokens and 1 <= L <= 64.
 *
 * Execution: L CTAs of 256 threads on `stream` (CTA l owns layer l: its threads mark the routed
 * experts in a shared bitset with atomic ORs, then the threads of the set bits add one to their
 * counts, so no two threads write one count), asynchronous, no workspace, graph-capturable: the
 * ids are read on the device. Invalid shapes, strides, dtypes, alignment or aliasing throw
 * std::invalid_argument before any work is queued.
 */
// With device I32 offsets [L+1], counts is flat and offsets bound each layer's compact slice.
void iq_expert_route_counts(const Tensor& expert_ids, Tensor& counts, cudaStream_t stream,
                            const Tensor& offsets = {});

} // namespace ninfer::ops
