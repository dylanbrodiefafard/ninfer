#pragma once

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Host execution-resource promise for swa.
 *
 * positions[0,b] is row b's exact device-resident committed-context frontier. This envelope bounds
 * every row so a fixed launch can be captured and replayed without a host read.
 */
struct SwaContextExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

/**
 * Key-visibility rule of one registered swa geometry. For a live query at absolute position p_i
 * and a populated key at p_j (committed context or temporary query column):
 *   Symmetric: visible iff abs(p_i - p_j) < W, so every live temporary column is visible to
 *              every live query of its batch row.
 *   Causal:    visible iff 0 <= p_i - p_j < W, so temporary column j is visible to query column i
 *              only for j <= i.
 * Both rules admit committed keys at distance W - 1 and exclude distance W.
 */
enum class SwaMask : std::uint8_t {
    Symmetric,
    Causal,
};

/**
 * One registered swa geometry: query and KV head counts of width 128 (GQA group
 * query_heads / kv_heads) and the key-visibility rule. The Op admits exactly the instances below
 * and compiles one kernel family per instance. Each instance admits the cyclic windows
 * swa_window_registered() lists; swa() takes W from the context capacity.
 */
struct SwaGeometry {
    std::int32_t query_heads;
    std::int32_t kv_heads;
    SwaMask mask;

    [[nodiscard]] constexpr bool operator==(const SwaGeometry&) const noexcept = default;
};

// Qwen3.8 DFlash2 drafters (27B and Flash-Next): 32 query and 8 KV heads (group 4), symmetric
// block attention, W=2048 or W=4096.
inline constexpr SwaGeometry kQwen38DflashSwa{32, 8, SwaMask::Symmetric};
// Qwen4-35B-A3B DFlash2 drafter: 16 query and 2 KV heads (group 8), causal, W=2048.
inline constexpr SwaGeometry kQwen4DflashSwa{16, 2, SwaMask::Causal};

[[nodiscard]] constexpr bool swa_geometry_registered(SwaGeometry geometry) noexcept {
    return geometry == kQwen38DflashSwa || geometry == kQwen4DflashSwa;
}

[[nodiscard]] constexpr bool swa_window_registered(SwaGeometry geometry,
                                                   std::uint32_t window) noexcept {
    return (geometry == kQwen38DflashSwa && (window == 2048 || window == 4096)) ||
           (geometry == kQwen4DflashSwa && window == 2048);
}

/**
 * Op: sliding-window grouped-query attention over a cyclic committed context plus a temporary
 * query block
 *
 * geometry is one of the registered SwaGeometry instances; D=128. q/out are contiguous BF16
 * [128,Hq,T,B], query_k/query_v are contiguous BF16 [128,Hkv,T,B], positions is contiguous device
 * I32 [T,B], valid_columns and lanes are contiguous device I32 [B]. Query head h reads KV head
 * h / (Hq/Hkv). Row b has V=valid_columns[b] live query columns with positions[i,b]=L[b]+i for
 * i<V; lanes[b] selects its cyclic-cache lane. Columns i>=V are an inert physical tail and produce
 * zero output.
 *
 * The read-only cyclic context has a capacity W that swa_window_registered() admits for geometry
 * and contains committed absolute positions [max(0,L-W),L), with absolute position p stored at
 * physical slot p mod W. Query K/V is a separate temporary segment at positions [L,L+V). Each live
 * query attends to the populated keys that geometry.mask admits (SwaMask), with softmax over the
 * scaled dot products. scale is 1/sqrt(128).
 *
 * Context and query K/V are unchanged. out is the only observable mutation and is completely
 * overwritten. The current optimized implementation domain is T=1..16, B=1..12 on sm_120a.
 *
 * The caller guarantees min_context <= L <= max_context, sequential nonnegative positions, and
 * that the cyclic context contains the declared live interval. The execution envelope may affect
 * finite launch selection and workspace capacity, never the admitted key set. An unregistered
 * geometry, operand shapes that do not match it, or an unregistered context capacity throw
 * std::invalid_argument before any work is enqueued.
 */
void swa(SwaGeometry geometry, const Tensor& q, const Tensor& query_k, const Tensor& query_v,
         const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes, float scale,
         const CyclicKVCacheLayerView& context, SwaContextExecutionEnvelope envelope,
         WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * Returns the transient arena capacity required for every T in the inclusive optimized interval
 * and every B in [1, batch_size] at one registered geometry and every window it admits. The
 * execution envelope is the fixed profile; invalid geometries, profiles or intervals throw.
 */
[[nodiscard]] std::size_t swa_workspace_capacity_bytes(SwaGeometry geometry,
                                                       SwaContextExecutionEnvelope envelope,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens,
                                                       std::int32_t batch_size);

} // namespace ninfer::ops
