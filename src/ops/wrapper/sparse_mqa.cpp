// ninfer::ops - sparse MQA and state row codec wrappers: public contract validation.
#include "ninfer/ops/sparse_mqa.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/launcher/sparse_mqa.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kMaxColumns = 1 << 20;

[[noreturn]] void fail(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) % 16) == 0; }

// A non-null, 16-byte aligned contiguous tensor of `dtype` and exactly the given extents.
void require_dense(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   const char* op, const char* name) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != 1) {
        fail(op, std::string(name) + " has the wrong dtype or shape");
    }
    if (t.data == nullptr || !aligned16(t.data) || !t.is_contiguous()) {
        fail(op, std::string(name) + " must be non-null, contiguous and 16-byte aligned");
    }
}

// Device I32 [T] column metadata; returns T.
std::int32_t require_columns(const Tensor& positions, const char* op) {
    const std::int32_t columns = positions.ne[0];
    if (columns <= 0 || columns > kMaxColumns) { fail(op, "column count out of range"); }
    require_dense(positions, DType::I32, columns, 1, 1, op, "positions");
    return columns;
}

// A U8 [row_bytes, rows, planes] row tensor: rows contiguous at nb[1] = row_bytes, nb[2] a
// multiple of 16 covering every row.
void require_rows(const Tensor& t, std::int32_t row_bytes, std::int32_t rows, const char* op,
                  const char* name) {
    if (t.dtype != DType::U8 || t.ne[0] != row_bytes || (rows > 0 && t.ne[1] != rows) ||
        t.ne[1] <= 0 || t.ne[2] <= 0 || t.ne[3] != 1) {
        fail(op, std::string(name) + " has the wrong dtype or shape");
    }
    if (t.data == nullptr || !aligned16(t.data) || t.nb[0] != 1 || t.nb[1] != row_bytes ||
        t.nb[2] % 16 != 0 || t.nb[2] < static_cast<std::int64_t>(row_bytes) * t.ne[1]) {
        fail(op, std::string(name) + " must be 16-byte aligned rows with whole-row strides");
    }
}

void require_ring(const SwaRing& ring, const char* op) {
    require_rows(ring.rows, kSwaRowBytes, kSwaRingSlots, op, "ring");
}

void require_compressed(const CompressedKvState& state, const char* op) {
    if (state.ratio != 1 && state.ratio != 2) { fail(op, "ratio must be 1 or 2"); }
    const std::int32_t rows = kCompressedPageTokens / state.ratio;
    require_rows(state.main, kMainKvRowBytes, rows, op, "main plane");
    require_rows(state.index_codes, kIndexKeyCodeBytes, rows, op, "index code plane");
    // Scale rows are 4 bytes: only 4-byte alignment of each row is needed, and the plane is read
    // as whole 4-byte words.
    const Tensor& scales = state.index_scales;
    if (scales.dtype != DType::U8 || scales.ne[0] != kIndexKeyScaleBytes || scales.ne[1] != rows ||
        scales.ne[3] != 1 || scales.nb[1] != kIndexKeyScaleBytes || scales.data == nullptr ||
        !aligned16(scales.data) || scales.nb[2] % 16 != 0 ||
        scales.nb[2] < static_cast<std::int64_t>(kIndexKeyScaleBytes) * rows) {
        fail(op, "index scale plane has the wrong shape or strides");
    }
    if (state.main.ne[2] != state.index_codes.ne[2] || state.main.ne[2] != scales.ne[2]) {
        fail(op, "planes must have the same page count");
    }
    const Tensor& tables = state.block_tables;
    if (tables.dtype != DType::I32 || tables.ne[0] <= 0 || tables.ne[1] <= 0 || tables.ne[2] != 1 ||
        tables.ne[3] != 1 || tables.data == nullptr || !tables.is_contiguous()) {
        fail(op, "block_tables must be contiguous I32 [L, R]");
    }
}

void require_weight(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, const char* op,
                    const char* name) {
    require_dense(t, dtype, n0, n1, 1, op, name);
}

std::int32_t require_swa_append(const Tensor& kv, const Tensor& weight, const Tensor& positions,
                                const Tensor& lanes, const SwaRing& ring, const char* op) {
    const std::int32_t t = require_columns(positions, op);
    require_dense(lanes, DType::I32, t, 1, 1, op, "lanes");
    require_dense(kv, DType::FP32, kSwaRowDim, t, 1, op, "kv");
    require_weight(weight, DType::FP32, kSwaRowDim, 1, op, "norm_weight");
    require_ring(ring, op);
    return t;
}

struct RowSpan {
    std::uintptr_t start = 0;
    std::uint64_t bytes  = 0;
};

// Dense rows or validated row/group strides; empty view omitted.
RowSpan row_span(const Tensor& t, const char* op) {
    if (t.data == nullptr) { return {}; }
    if (t.ne[2] == 1) { return {reinterpret_cast<std::uintptr_t>(t.data), t.bytes()}; }
    const auto stride    = static_cast<std::uint64_t>(t.nb[2]);
    const auto row_bytes = static_cast<std::uint64_t>(t.nb[1]) * t.ne[1];
    const auto preceding = static_cast<std::uint64_t>(t.ne[2] - 1);
    if (preceding > (std::numeric_limits<std::int64_t>::max() - row_bytes) / stride) {
        fail(op, "row span exceeds device indexing range");
    }
    return {reinterpret_cast<std::uintptr_t>(t.data), preceding * stride + row_bytes};
}

bool overlaps(RowSpan a, RowSpan b) {
    return a.bytes != 0 && b.bytes != 0 &&
           (a.start <= b.start ? b.start - a.start < a.bytes : a.start - b.start < b.bytes);
}

} // namespace

void kv_row_encode(const Tensor& x, KvRowCodec codec, Tensor& codes, Tensor& scales,
                   cudaStream_t stream) {
    constexpr const char* kOp = "kv_row_encode";
    const bool mxfp4          = codec == KvRowCodec::E2M1_UE8M0_G32;
    const std::int32_t dim    = mxfp4 ? kIndexKeyDim : kSwaRowDim;
    const std::int32_t rows   = x.ne[1];
    if (x.dtype != DType::FP32 || x.ne[0] != dim || rows <= 0 || rows > (1 << 24) || x.ne[2] != 1 ||
        x.ne[3] != 1 || x.nb[0] != 4 || x.nb[1] % 16 != 0 || x.data == nullptr ||
        !aligned16(x.data)) {
        fail(kOp, "x must be FP32 [D, N] with 16-byte aligned rows");
    }
    const std::int32_t code_bytes = codec == KvRowCodec::E4M3_UE8M0_G32  ? kSwaRowBytes
                                    : codec == KvRowCodec::E2M1_E4M3_G16 ? kMainKvRowBytes
                                                                         : kIndexKeyCodeBytes;
    if (codes.dtype != DType::U8 || codes.ne[0] != code_bytes || codes.ne[1] != rows ||
        codes.ne[2] != 1 || codes.ne[3] != 1 || codes.nb[0] != 1 || codes.nb[1] % 16 != 0 ||
        codes.data == nullptr || !aligned16(codes.data)) {
        fail(kOp, "codes must be U8 [row bytes, N] with 16-byte aligned rows");
    }
    if (mxfp4) {
        if (scales.dtype != DType::U8 || scales.ne[0] != kIndexKeyScaleBytes ||
            scales.ne[1] != rows || scales.ne[2] != 1 || scales.ne[3] != 1 || scales.nb[0] != 1 ||
            scales.nb[1] % 4 != 0 || scales.data == nullptr || !aligned16(scales.data)) {
            fail(kOp, "scales must be U8 [4, N]");
        }
    } else if (scales.data != nullptr) {
        fail(kOp, "scales must be empty for this codec");
    }
    detail::kv_row_encode_launch(x, codec, codes, scales, stream);
}

void swa_kv_append(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                   const Tensor& lanes, TailRope rope, SwaRing& ring, cudaStream_t stream) {
    require_swa_append(kv, norm_weight, positions, lanes, ring, "swa_kv_append");
    detail::swa_kv_row_launch(kv, norm_weight, positions, &lanes, rope, &ring, nullptr, stream);
}

void swa_kv_append_normalized_query(const Tensor& kv, const Tensor& kv_weight,
                                    const Tensor& positions, const Tensor& lanes, TailRope rope,
                                    SwaRing& ring, const Tensor& q, const Tensor& query_weight,
                                    I8G32Activation& query_i8, Tensor* query_bf16,
                                    cudaStream_t stream) {
    constexpr const char* kOp = "swa_kv_append_normalized_query";
    constexpr auto dim        = kSwaNormalizedQueryDim;
    const std::int32_t t      = require_swa_append(kv, kv_weight, positions, lanes, ring, kOp);
    require_dense(q, DType::FP32, dim, t, 1, kOp, "q");
    require_weight(query_weight, DType::FP32, dim, 1, kOp, "query_weight");
    if (detail::validate_i8g32_activation(query_i8, dim, kOp) != t) {
        fail(kOp, "query output column count differs from the input");
    }
    if (query_bf16 != nullptr) {
        require_dense(*query_bf16, DType::BF16, dim, t, 1, kOp, "query_bf16");
    }
    const std::array writes{row_span(ring.rows, kOp), row_span(query_i8.codes, kOp),
                            row_span(query_i8.group_params, kOp),
                            query_bf16 == nullptr ? RowSpan{} : row_span(*query_bf16, kOp)};
    for (std::size_t i = 0; i < writes.size(); ++i) {
        for (const Tensor* read : {&kv, &kv_weight, &positions, &lanes, &q, &query_weight}) {
            if (overlaps(writes[i], row_span(*read, kOp))) { fail(kOp, "output overlaps input"); }
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (overlaps(writes[i], writes[j])) { fail(kOp, "outputs overlap"); }
        }
    }
    detail::swa_kv_append_normalized_query_launch(kv, kv_weight, positions, lanes, rope, ring, q,
                                                  query_weight, query_i8, query_bf16, stream);
}

void swa_kv_stage(const Tensor& kv, const Tensor& norm_weight, const Tensor& positions,
                  TailRope rope, SwaStaging& staging, cudaStream_t stream) {
    constexpr const char* kOp = "swa_kv_stage";
    const std::int32_t t      = require_columns(positions, kOp);
    require_dense(kv, DType::FP32, kSwaRowDim, t, 1, kOp, "kv");
    require_weight(norm_weight, DType::FP32, kSwaRowDim, 1, kOp, "norm_weight");
    require_rows(staging.rows, kSwaRowBytes, 0, kOp, "staging");
    if (staging.rows.ne[2] != 1 || staging.start < 0) {
        fail(kOp, "staging must be U8 [528, S] with a non-negative start");
    }
    detail::swa_kv_row_launch(kv, norm_weight, positions, nullptr, rope, nullptr, &staging, stream);
}

void swa_ring_commit(const SwaStaging& staging, std::int32_t count, std::int32_t lane,
                     SwaRing& ring, cudaStream_t stream) {
    constexpr const char* kOp = "swa_ring_commit";
    require_rows(staging.rows, kSwaRowBytes, 0, kOp, "staging");
    require_ring(ring, kOp);
    if (staging.rows.ne[2] != 1 || staging.start < 0 || count < 1 || count > staging.rows.ne[1] ||
        lane < 0 || lane >= ring.rows.ne[2]) {
        fail(kOp, "count must be in [1, S] and lane in [0, R)");
    }
    detail::swa_ring_commit_launch(staging, count, lane, ring, stream);
}

void kv_compress(const Tensor& kv, const Tensor& score, const Tensor& pending,
                 const Tensor& norm_weight, const Tensor& index_key_weight,
                 const Tensor& index_key_norm, const Tensor& positions, const Tensor& lanes,
                 TailRope rope, CompressedKvState& state, cudaStream_t stream) {
    constexpr const char* kOp = "kv_compress";
    const std::int32_t t      = require_columns(positions, kOp);
    require_dense(lanes, DType::I32, t, 1, 1, kOp, "lanes");
    require_dense(kv, DType::FP32, kMainKvRowDim, t, 1, kOp, "kv");
    require_compressed(state, kOp);
    if (state.ratio == 2) {
        require_dense(score, DType::FP32, kMainKvRowDim, t, 1, kOp, "score");
        if (pending.dtype != DType::FP32 || pending.ne[0] != kMainKvRowDim || pending.ne[1] != 2 ||
            pending.ne[2] != state.block_tables.ne[1] || pending.ne[3] != 1 ||
            pending.data == nullptr || !pending.is_contiguous() || !aligned16(pending.data)) {
            fail(kOp, "pending must be contiguous FP32 [512, 2, R]");
        }
    } else if (score.data != nullptr || pending.data != nullptr) {
        fail(kOp, "score and pending must be empty at ratio 1");
    }
    require_weight(norm_weight, DType::FP32, kMainKvRowDim, 1, kOp, "norm_weight");
    require_weight(index_key_weight, DType::BF16, kMainKvRowDim, kIndexKeyDim, kOp,
                   "index_key_weight");
    require_weight(index_key_norm, DType::FP32, kIndexKeyDim, 1, kOp, "index_key_norm");
    detail::kv_compress_launch(kv, score, pending, norm_weight, index_key_weight, index_key_norm,
                               positions, lanes, rope, state, stream);
}

void kv_compress_commit(const Tensor& kv, const Tensor& score, const Tensor& positions,
                        const Tensor& lanes, const Tensor& columns, Tensor& pending,
                        cudaStream_t stream) {
    constexpr const char* kOp = "kv_compress_commit";
    const std::int32_t t      = require_columns(positions, kOp);
    require_dense(lanes, DType::I32, t, 1, 1, kOp, "lanes");
    require_dense(kv, DType::FP32, kMainKvRowDim, t, 1, kOp, "kv");
    require_dense(score, DType::FP32, kMainKvRowDim, t, 1, kOp, "score");
    const std::int32_t n = columns.ne[0];
    if (n <= 0 || n > kMaxColumns) { fail(kOp, "columns must list 1 to 2^20 entries"); }
    // The kernel reads one I32 entry per CTA, so the list needs only element alignment and may
    // start at any entry of a larger list.
    if (columns.dtype != DType::I32 || columns.ne[1] != 1 || columns.ne[2] != 1 ||
        columns.ne[3] != 1) {
        fail(kOp, "columns has the wrong dtype or shape");
    }
    if (columns.data == nullptr || !columns.is_contiguous() ||
        reinterpret_cast<std::uintptr_t>(columns.data) % alignof(std::int32_t) != 0) {
        fail(kOp, "columns must be non-null, contiguous and 4-byte aligned");
    }
    if (pending.dtype != DType::FP32 || pending.ne[0] != kMainKvRowDim || pending.ne[1] != 2 ||
        pending.ne[2] <= 0 || pending.ne[3] != 1 || pending.data == nullptr ||
        !pending.is_contiguous() || !aligned16(pending.data)) {
        fail(kOp, "pending must be contiguous FP32 [512, 2, R]");
    }
    detail::kv_compress_commit_launch(kv, score, positions, lanes, columns, pending, stream);
}

std::size_t index_select_workspace_bytes(std::int32_t columns, const CompressedKvState& state,
                                         IndexSelectMode mode) {
    constexpr const char* kOp = "index_select_workspace_bytes";
    if (columns <= 0 || columns > kMaxColumns) { fail(kOp, "column count out of range"); }
    require_compressed(state, kOp);
    return detail::index_select_plan(columns, state, mode).workspace_bytes();
}

void index_select(const Tensor& index_query, const Tensor& head_weights, const Tensor& positions,
                  const Tensor& lanes, const CompressedKvState& state, TailRope rope,
                  IndexSelectMode mode, const Tensor& pool_in, Tensor& topk, Tensor& pool_out,
                  WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp = "index_select";
    const std::int32_t t      = require_columns(positions, kOp);
    require_dense(lanes, DType::I32, t, 1, 1, kOp, "lanes");
    require_dense(index_query, DType::FP32, kIndexKeyDim, kIndexHeads, t, kOp, "index_query");
    require_dense(head_weights, DType::FP32, kIndexHeads, t, 1, kOp, "head_weights");
    require_compressed(state, kOp);
    require_dense(topk, DType::I32, kIndexTopK, t, 1, kOp, "topk");
    if (mode == IndexSelectMode::PoolMasked) {
        require_dense(pool_in, DType::I32, kCandidateBlocks, t, 1, kOp, "pool_in");
    } else if (pool_in.data != nullptr) {
        fail(kOp, "pool_in must be empty unless PoolMasked");
    }
    if (mode == IndexSelectMode::FullWithPool) {
        require_dense(pool_out, DType::I32, kCandidateBlocks, t, 1, kOp, "pool_out");
    } else if (pool_out.data != nullptr) {
        fail(kOp, "pool_out must be empty unless FullWithPool");
    }
    const detail::IndexSelectPlan plan = detail::index_select_plan(t, state, mode);
    auto scope                         = workspace.scope();
    detail::IndexSelectWorkspace scratch{};
    const auto take = [&](std::size_t bytes) {
        return bytes != 0 ? workspace.alloc_bytes(bytes, 256).data : nullptr;
    };
    scratch.keys      = static_cast<std::uint32_t*>(take(plan.keys_bytes));
    scratch.rows      = static_cast<std::int32_t*>(take(plan.rows_bytes));
    scratch.counts    = static_cast<std::int32_t*>(take(plan.counts_bytes));
    scratch.unit_keys = static_cast<std::uint32_t*>(take(plan.unit_keys_bytes));
    detail::index_select_launch(index_query, head_weights, positions, lanes, state, rope, mode,
                                pool_in, topk, pool_out, plan, scratch, stream);
}

namespace {

void validate_attention(const Tensor& q, const Tensor& lanes, const SwaRing& ring,
                        const SwaStaging* staging, const SparseMqaSelection* selection,
                        const Tensor& sinks, std::int32_t t, const char* op) {
    require_dense(lanes, DType::I32, t, 1, 1, op, "lanes");
    require_dense(q, DType::BF16, kSparseMqaHeadDim, kSparseMqaHeads, t, op, "q");
    require_weight(sinks, DType::FP32, kSparseMqaHeads, 1, op, "sinks");
    require_ring(ring, op);
    if (staging != nullptr) {
        require_rows(staging->rows, kSwaRowBytes, 0, op, "staging");
        if (staging->rows.ne[2] != 1 || staging->start < 0) {
            fail(op, "staging must be U8 [528, S] with a non-negative start");
        }
    }
    if (selection != nullptr) {
        if (selection->state == nullptr) { fail(op, "selection needs a state"); }
        require_compressed(*selection->state, op);
        const std::int32_t n = selection->topk.ne[0];
        if (n <= 0 || n > kIndexTopK) { fail(op, "selection lists 1 to 512 rows per column"); }
        require_dense(selection->topk, DType::I32, n, t, 1, op, "topk");
    }
}

} // namespace

namespace {

// The merge partials of a split call, from `workspace` (null when the call does not split).
float* attention_partials(const Tensor& positions, const SparseMqaSelection* selection,
                          WorkspaceArena& workspace) {
    const std::size_t bytes = detail::attention_workspace_bytes(
        positions.ne[0], kSparseMqaWindow + (selection != nullptr ? selection->topk.ne[0] : 0));
    return bytes != 0 ? static_cast<float*>(workspace.alloc_bytes(bytes, 256).data) : nullptr;
}

} // namespace

std::size_t sparse_mqa_attention_workspace_bytes(std::int32_t columns, std::int32_t selected) {
    constexpr const char* kOp = "sparse_mqa_attention_workspace_bytes";
    if (columns <= 0 || columns > kMaxColumns) { fail(kOp, "column count out of range"); }
    if (selected < 0 || selected > kIndexTopK) { fail(kOp, "selected must lie in [0, 512]"); }
    const std::size_t bytes =
        detail::attention_workspace_bytes(columns, kSparseMqaWindow + selected);
    // The slack covers an unaligned arena top.
    return bytes != 0 ? bytes + 256 : 0;
}

std::size_t sparse_mqa_block_attention_workspace_bytes(std::int32_t columns) {
    constexpr const char* kOp = "sparse_mqa_block_attention_workspace_bytes";
    if (columns <= 0 || columns > kMaxColumns) { fail(kOp, "column count out of range"); }
    const std::size_t bytes = detail::attention_workspace_bytes(columns, kSparseMqaBlockWindow);
    return bytes != 0 ? bytes + 256 : 0;
}

void sparse_mqa_block_attention(const Tensor& q, const Tensor& positions, const Tensor& window_ends,
                                const Tensor& lanes, const SwaRing& ring, const Tensor& sinks,
                                TailRope rope, I8G32Activation& out, WorkspaceArena& workspace,
                                cudaStream_t stream) {
    constexpr const char* kOp = "sparse_mqa_block_attention";
    const std::int32_t t      = require_columns(positions, kOp);
    validate_attention(q, lanes, ring, nullptr, nullptr, sinks, t, kOp);
    require_dense(window_ends, DType::I32, t, 1, 1, kOp, "window_ends");
    if (detail::validate_i8g32_activation(out, kSparseMqaHeads * kSparseMqaHeadDim, kOp) != t) {
        fail(kOp, "out must have T columns");
    }
    auto scope              = workspace.scope();
    const std::size_t bytes = detail::attention_workspace_bytes(t, kSparseMqaBlockWindow);
    float* partials =
        bytes != 0 ? static_cast<float*>(workspace.alloc_bytes(bytes, 256).data) : nullptr;
    detail::sparse_mqa_attention_launch(q, positions, &window_ends, lanes, ring, nullptr, nullptr,
                                        sinks, rope, nullptr, &out, partials, stream);
}

void sparse_mqa_attention(const Tensor& q, const Tensor& positions, const Tensor& lanes,
                          const SwaRing& ring, const SwaStaging* staging,
                          const SparseMqaSelection* selection, const Tensor& sinks, TailRope rope,
                          Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp = "sparse_mqa_attention";
    const std::int32_t t      = require_columns(positions, kOp);
    validate_attention(q, lanes, ring, staging, selection, sinks, t, kOp);
    require_dense(out, DType::BF16, kSparseMqaHeadDim, kSparseMqaHeads, t, kOp, "out");
    auto scope = workspace.scope();
    detail::sparse_mqa_attention_launch(
        q, positions, nullptr, lanes, ring, staging, selection, sinks, rope, &out, nullptr,
        attention_partials(positions, selection, workspace), stream);
}

void sparse_mqa_attention(const Tensor& q, const Tensor& positions, const Tensor& lanes,
                          const SwaRing& ring, const SwaStaging* staging,
                          const SparseMqaSelection* selection, const Tensor& sinks, TailRope rope,
                          I8G32Activation& out, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp = "sparse_mqa_attention";
    const std::int32_t t      = require_columns(positions, kOp);
    validate_attention(q, lanes, ring, staging, selection, sinks, t, kOp);
    if (detail::validate_i8g32_activation(out, kSparseMqaHeads * kSparseMqaHeadDim, kOp) != t) {
        fail(kOp, "out must have T columns");
    }
    auto scope = workspace.scope();
    detail::sparse_mqa_attention_launch(
        q, positions, nullptr, lanes, ring, staging, selection, sinks, rope, nullptr, &out,
        attention_partials(positions, selection, workspace), stream);
}

} // namespace ninfer::ops
