#pragma once

// ninfer::ops::detail - private launch entries of the sparse MQA Ops and the state row encoder.
// Arguments are validated by the wrappers (ops/wrapper/sparse_mqa.cpp, kv_row_encode.cpp).

#include "ninfer/ops/sparse_mqa.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

void kv_row_encode_launch(const Tensor& x, KvRowCodec codec, Tensor& codes, Tensor& scales,
                          cudaStream_t stream);

void swa_kv_row_launch(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                       const Tensor* lanes, TailRope rope, const SwaRing* ring,
                       const SwaStaging* staging, cudaStream_t stream);

void swa_kv_append_normalized_query_launch(const Tensor& kv, const Tensor& kv_weight,
                                           const Tensor& positions, const Tensor& lanes,
                                           TailRope rope, SwaRing& ring, const Tensor& q,
                                           const Tensor& query_weight, I8G32Activation& query_i8,
                                           const Tensor* query_bf16, cudaStream_t stream);

void swa_ring_commit_launch(const SwaStaging& staging, std::int32_t count, std::int32_t lane,
                            SwaRing& ring, cudaStream_t stream);

void kv_compress_launch(const Tensor& kv, const Tensor& score, const Tensor& pending,
                        const Tensor& norm_weight, const Tensor& index_key_weight,
                        const Tensor& index_key_norm, const Tensor& positions, const Tensor& lanes,
                        TailRope rope, CompressedKvState& state, cudaStream_t stream);

void kv_compress_commit_launch(const Tensor& kv, const Tensor& score, const Tensor& positions,
                               const Tensor& lanes, const Tensor& columns, Tensor& pending,
                               cudaStream_t stream);

// The launch shape of index_select: `slices` slice CTAs per column, launches of at most
// `group_columns` columns, and the per-launch workspace parts (all zero when slices = 1, where
// each slice lists its column directly). A function of the shapes only, so a captured graph
// replays it unchanged.
struct IndexSelectPlan {
    std::int32_t slices         = 1;
    std::int32_t group_columns  = 1;
    std::size_t keys_bytes      = 0;
    std::size_t rows_bytes      = 0;
    std::size_t counts_bytes    = 0;
    std::size_t unit_keys_bytes = 0;

    [[nodiscard]] std::size_t workspace_bytes() const noexcept {
        // Each part is a 256-aligned allocation; the slack covers an unaligned arena top.
        const std::size_t parts = keys_bytes + rows_bytes + counts_bytes + unit_keys_bytes;
        return parts == 0 ? 0 : parts + 4 * 256;
    }
};

// Device pointers of the plan's workspace parts (null for empty parts).
struct IndexSelectWorkspace {
    std::uint32_t* keys      = nullptr;
    std::int32_t* rows       = nullptr;
    std::int32_t* counts     = nullptr;
    std::uint32_t* unit_keys = nullptr;
};

[[nodiscard]] IndexSelectPlan
index_select_plan(std::int32_t columns, const CompressedKvState& state, IndexSelectMode mode);

void index_select_launch(const Tensor& index_query, const Tensor& head_weights,
                         const Tensor& positions, const Tensor& lanes,
                         const CompressedKvState& state, TailRope rope, IndexSelectMode mode,
                         const Tensor& pool_in, Tensor& topk, Tensor& pool_out,
                         const IndexSelectPlan& plan, const IndexSelectWorkspace& workspace,
                         cudaStream_t stream);

// Key splits per (column, head group) of sparse_mqa_attention for `columns` columns of `slots` key
// slots (the window's plus the selection entries): the largest count that keeps the call in one
// wave at one CTA per SM, at most one split per 64-slot chunk, with no more clusters than the
// device holds at once (clusters of one CTA per SM pack into GPCs).
[[nodiscard]] int attention_splits(std::int32_t columns, std::int32_t slots);

// Bytes of the merge partials of a split call (zero when the call does not split).
[[nodiscard]] std::size_t attention_workspace_bytes(std::int32_t columns, std::int32_t slots);

// Exactly one of out_bf16 and out_i8g32 is non-null. With window_ends (the block window) the
// window has kSparseMqaBlockWindow slots ending at window_ends[t], and staging and selection are
// null; otherwise kSparseMqaWindow slots ending at each column's position. partials holds
// attention_workspace_bytes(T, slots) bytes (null when that is zero).
void sparse_mqa_attention_launch(const Tensor& q, const Tensor& positions,
                                 const Tensor* window_ends, const Tensor& lanes,
                                 const SwaRing& ring, const SwaStaging* staging,
                                 const SparseMqaSelection* selection, const Tensor& sinks,
                                 TailRope rope, Tensor* out_bf16, I8G32Activation* out_i8g32,
                                 float* partials, cudaStream_t stream);

} // namespace ninfer::ops::detail
