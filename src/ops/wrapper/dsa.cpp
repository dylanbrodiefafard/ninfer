// ninfer::ops - DSA wrapper: implements the public api, validates parameters, carves the
// workspace, and dispatches to the launcher. Host-compiled; never includes the kernel code.
#include "ninfer/ops/dsa.h"

#include "ops/launcher/dsa.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

// The launch grids carry W*B in a dimension limited to 65535.
constexpr std::int32_t kMaximumWidth  = 65535;
constexpr std::size_t kWorkspaceAlign = 256;

static_assert(kDsaPageTokens == kPagedKVPageSize);

constexpr std::size_t align_up(std::size_t bytes) {
    return (bytes + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

void require(bool condition, const char* op, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool aligned16(const void* pointer) {
    return (reinterpret_cast<std::uintptr_t>(pointer) % 16) == 0;
}

void require_tensor(const Tensor& t, DType dtype, std::int32_t ne0, std::int32_t ne1,
                    std::int32_t ne2, std::int32_t ne3, const char* op, const char* what) {
    require(t.dtype == dtype && t.ne[0] == ne0 && t.ne[1] == ne1 && t.ne[2] == ne2 &&
                t.ne[3] == ne3 && t.is_contiguous() && t.data != nullptr && aligned16(t.data),
            op, what);
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

void require_disjoint(std::initializer_list<const Tensor*> tensors, const char* op,
                      const char* what) {
    for (auto first = tensors.begin(); first != tensors.end(); ++first) {
        for (auto second = first + 1; second != tensors.end(); ++second) {
            require(!overlaps(**first, **second), op, what);
        }
    }
}

bool plane_shaped(const Tensor& t, std::int32_t lead, std::int32_t pages) {
    return t.dtype == DType::U8 && t.ne[0] == lead && t.ne[1] == kDsaPageTokens &&
           t.ne[2] == pages && t.ne[3] == 1 && t.is_contiguous() && t.data != nullptr &&
           aligned16(t.data);
}

// Validates every plane and the block tables of the paged state and returns its raw planes.
detail::DsaStatePlanes state_planes(const DsaPagedState& state, const char* op) {
    const std::int32_t pages = state.k_codes.ne[2];
    require(pages >= 1 && pages <= kDsaMaximumPages, op, "state must hold 1 to 2^24 pages");
    require(plane_shaped(state.k_codes, kDsaHeadDim, pages) &&
                plane_shaped(state.v_codes, kDsaHeadDim, pages),
            op, "state k_codes and v_codes must be aligned contiguous U8 [256,64,P]");
    require(plane_shaped(state.k_scales, kDsaKvGroups, pages) &&
                plane_shaped(state.v_scales, kDsaKvGroups, pages),
            op, "state k_scales and v_scales must be aligned contiguous U8 [2,64,P]");
    require(plane_shaped(state.index_codes, kDsaIndexHeadDim, pages), op,
            "state index_codes must be aligned contiguous U8 [128,64,P]");
    require(plane_shaped(state.index_scales, 1, pages), op,
            "state index_scales must be aligned contiguous U8 [1,64,P]");
    const Tensor& tables = state.block_tables;
    require(tables.dtype == DType::I32 && tables.ne[0] >= 1 &&
                tables.ne[0] <= kDsaMaximumCapacity / kDsaPageTokens && tables.ne[1] >= 1 &&
                tables.ne[2] == 1 && tables.ne[3] == 1 && tables.is_contiguous() &&
                tables.data != nullptr && aligned16(tables.data),
            op, "block_tables must be aligned contiguous I32 [L,rows] with 64 L <= 1048576");
    require_disjoint({&state.k_codes, &state.v_codes, &state.k_scales, &state.v_scales,
                      &state.index_codes, &state.index_scales, &state.block_tables},
                     op, "state planes must be disjoint");
    return detail::DsaStatePlanes{static_cast<std::uint8_t*>(state.k_codes.data),
                                  static_cast<std::uint8_t*>(state.v_codes.data),
                                  static_cast<std::uint8_t*>(state.k_scales.data),
                                  static_cast<std::uint8_t*>(state.v_scales.data),
                                  static_cast<std::uint8_t*>(state.index_codes.data),
                                  static_cast<std::uint8_t*>(state.index_scales.data),
                                  static_cast<const std::int32_t*>(tables.data),
                                  tables.ne[0],
                                  tables.ne[1],
                                  pages};
}

void require_disjoint_from_state(const Tensor& tensor, const DsaPagedState& state, const char* op,
                                 const char* what) {
    for (const Tensor* plane : {&state.k_codes, &state.v_codes, &state.k_scales, &state.v_scales,
                                &state.index_codes, &state.index_scales, &state.block_tables}) {
        require(!overlaps(tensor, *plane), op, what);
    }
}

// Validates the device slots I32 [W,B] and lanes I32 [B] of a lane-batched call.
detail::DsaColumns columns_of(const Tensor& slots, const Tensor& lanes, const char* op) {
    const std::int32_t width = slots.ne[0];
    const std::int32_t rows  = slots.ne[1];
    require(width >= 1 && rows >= 1 && static_cast<std::int64_t>(width) * rows <= kMaximumWidth, op,
            "W*B must be in [1,65535]");
    require_tensor(slots, DType::I32, width, rows, 1, 1, op,
                   "slots must be aligned contiguous I32 [W,B]");
    require_tensor(lanes, DType::I32, rows, 1, 1, 1, op,
                   "lanes must be aligned contiguous I32 [B]");
    return {static_cast<const std::int32_t*>(slots.data),
            static_cast<const std::int32_t*>(lanes.data), width, rows};
}

const std::uint16_t* bf16_data(const Tensor& t) {
    return static_cast<const std::uint16_t*>(t.data);
}

constexpr std::size_t query_bytes(std::int32_t queries) {
    return static_cast<std::size_t>(queries) * kDsaIndexHeads * kDsaIndexHeadDim * sizeof(float);
}

constexpr std::size_t head_bytes(std::int32_t queries) {
    return static_cast<std::size_t>(queries) * kDsaIndexHeads * sizeof(float);
}

constexpr std::size_t score_bytes(std::int32_t queries, std::int32_t max_visible_tokens) {
    return static_cast<std::size_t>(detail::dsa_score_chunk_queries(queries, max_visible_tokens)) *
           static_cast<std::size_t>(detail::dsa_score_stride(max_visible_tokens)) * sizeof(float);
}

std::size_t attention_accumulator_bytes(std::int32_t queries, std::int32_t splits) {
    return static_cast<std::size_t>(queries) * kDsaQueryHeads * static_cast<std::size_t>(splits) *
           kDsaHeadDim * sizeof(float);
}

std::size_t attention_stats_bytes(std::int32_t queries, std::int32_t splits) {
    return static_cast<std::size_t>(queries) * kDsaQueryHeads * static_cast<std::size_t>(splits) *
           2 * sizeof(float);
}

} // namespace

std::vector<PagedKVPlaneSpec> dsa_paged_plane_specs() {
    constexpr std::size_t kAlignment = 256;
    const PagedKVPlaneSpec codes{DType::U8, kDsaHeadDim, 1, kAlignment};
    const PagedKVPlaneSpec scales{DType::U8, kDsaKvGroups, 1, kAlignment};
    const PagedKVPlaneSpec index_codes{DType::U8, kDsaIndexHeadDim, 1, kAlignment};
    const PagedKVPlaneSpec index_scales{DType::U8, 1, 1, kAlignment};
    return {codes, codes, scales, scales, index_codes, index_scales};
}

void dsa_state_append(const Tensor& kv, const Tensor& index_key, const Tensor& key_norm_weight,
                      const Tensor& key_norm_bias, const Tensor& slots, const Tensor& lanes,
                      DsaPagedState& state, cudaStream_t stream) {
    constexpr const char* kOp           = "dsa_state_append";
    const detail::DsaColumns columns    = columns_of(slots, lanes, kOp);
    const detail::DsaStatePlanes planes = state_planes(state, kOp);
    require_tensor(kv, DType::BF16, 2 * kDsaHeadDim, columns.width, columns.rows, 1, kOp,
                   "kv must be aligned contiguous BF16 [512,W,B]");
    require_tensor(index_key, DType::BF16, kDsaIndexHeadDim, columns.width, columns.rows, 1, kOp,
                   "index_key must be aligned contiguous BF16 [128,W,B]");
    require_tensor(key_norm_weight, DType::BF16, kDsaIndexHeadDim, 1, 1, 1, kOp,
                   "key_norm_weight must be aligned contiguous BF16 [128]");
    require_tensor(key_norm_bias, DType::BF16, kDsaIndexHeadDim, 1, 1, 1, kOp,
                   "key_norm_bias must be aligned contiguous BF16 [128]");
    for (const Tensor* input :
         {&kv, &index_key, &key_norm_weight, &key_norm_bias, &slots, &lanes}) {
        require_disjoint_from_state(*input, state, kOp, "inputs must be disjoint from the state");
    }
    detail::dsa_state_append_launch(bf16_data(kv), bf16_data(index_key), bf16_data(key_norm_weight),
                                    bf16_data(key_norm_bias), columns, planes, stream);
}

std::size_t dsa_index_select_workspace_bytes(std::int32_t queries,
                                             std::int32_t max_visible_tokens) {
    if (queries < 1 || queries > kMaximumWidth || max_visible_tokens < 1 ||
        max_visible_tokens > kDsaMaximumCapacity) {
        throw std::invalid_argument(
            "dsa_index_select_workspace_bytes: queries or max_visible_tokens out of range");
    }
    if (max_visible_tokens <= kDsaTopK) { return 0; }
    return align_up(query_bytes(queries)) + align_up(head_bytes(queries)) +
           align_up(score_bytes(queries, max_visible_tokens));
}

void dsa_index_select(const Tensor& index_query, const Tensor& index_input,
                      const Tensor& head_weight, const DsaPagedState& state, const Tensor& slots,
                      const Tensor& lanes, std::int32_t max_visible_tokens, Tensor& selected_ids,
                      Tensor& selected_count, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* kOp           = "dsa_index_select";
    const detail::DsaColumns columns    = columns_of(slots, lanes, kOp);
    const detail::DsaStatePlanes planes = state_planes(state, kOp);
    const std::int32_t width            = columns.width;
    const std::int32_t rows             = columns.rows;
    require(max_visible_tokens >= 1 &&
                max_visible_tokens <= kDsaPageTokens * state.block_tables.ne[0],
            kOp, "max_visible_tokens must be in [1, lane capacity]");
    require_tensor(index_query, DType::BF16, kDsaIndexHeadDim, kDsaIndexHeads, width, rows, kOp,
                   "index_query must be aligned contiguous BF16 [128,4,W,B]");
    require_tensor(index_input, DType::BF16, kDsaIndexInputDim, width, rows, 1, kOp,
                   "index_input must be aligned contiguous BF16 [3072,W,B]");
    require_tensor(head_weight, DType::BF16, kDsaIndexInputDim, kDsaIndexHeads, 1, 1, kOp,
                   "head_weight must be aligned contiguous BF16 [4,3072] (ne {3072, 4})");
    require_tensor(selected_ids, DType::I32, kDsaTopK, width, rows, 1, kOp,
                   "selected_ids must be aligned contiguous I32 [2048,W,B]");
    require_tensor(selected_count, DType::I32, width, rows, 1, 1, kOp,
                   "selected_count must be aligned contiguous I32 [W,B]");
    require_disjoint(
        {&index_query, &index_input, &head_weight, &slots, &lanes, &selected_ids, &selected_count},
        kOp, "inputs and outputs must be disjoint");
    for (const Tensor* tensor :
         std::initializer_list<const Tensor*>{&index_query, &index_input, &head_weight, &slots,
                                              &lanes, &selected_ids, &selected_count}) {
        require_disjoint_from_state(*tensor, state, kOp, "tensors must be disjoint from the state");
    }
    const std::int32_t queries        = width * rows;
    const WorkspaceArena::Scope scope = workspace.scope();
    detail::DsaSelectWorkspace scratch{};
    if (max_visible_tokens > kDsaTopK) {
        const std::int32_t chunk = detail::dsa_score_chunk_queries(queries, max_visible_tokens);
        scratch.query            = static_cast<float*>(
            workspace.alloc(DType::FP32, {kDsaIndexHeadDim, kDsaIndexHeads, queries}).data);
        scratch.head =
            static_cast<float*>(workspace.alloc(DType::FP32, {kDsaIndexHeads, queries}).data);
        scratch.scores = static_cast<float*>(
            workspace.alloc(DType::FP32, {detail::dsa_score_stride(max_visible_tokens), chunk})
                .data);
    }
    detail::dsa_index_select_launch(
        bf16_data(index_query), bf16_data(index_input), bf16_data(head_weight), planes, columns,
        max_visible_tokens, static_cast<std::int32_t*>(selected_ids.data),
        static_cast<std::int32_t*>(selected_count.data), scratch, stream);
}

std::size_t dsa_selected_attention_workspace_bytes(std::int32_t queries,
                                                   std::int32_t selected_slots) {
    if (queries < 1 || queries > kMaximumWidth || selected_slots < 1 || selected_slots > kDsaTopK) {
        throw std::invalid_argument(
            "dsa_selected_attention_workspace_bytes: queries or selected_slots out of range");
    }
    const std::int32_t splits = detail::sparse_attention_splits(1, queries, selected_slots);
    if (splits == 1) { return 0; }
    return align_up(attention_accumulator_bytes(queries, splits)) +
           align_up(attention_stats_bytes(queries, splits));
}

void dsa_selected_attention(const Tensor& q, const Tensor& selected_ids,
                            const Tensor& selected_count, const Tensor& lanes,
                            const DsaPagedState& state, Tensor& out, WorkspaceArena& workspace,
                            cudaStream_t stream) {
    constexpr const char* kOp           = "dsa_selected_attention";
    const detail::DsaStatePlanes planes = state_planes(state, kOp);
    const std::int32_t selected_slots   = selected_ids.ne[0];
    const std::int32_t width            = selected_ids.ne[1];
    const std::int32_t rows             = selected_ids.ne[2];
    require(selected_slots >= 1 && selected_slots <= kDsaTopK, kOp,
            "selected_ids must hold 1 to 2048 slots per query");
    require(width >= 1 && rows >= 1 && static_cast<std::int64_t>(width) * rows <= kMaximumWidth,
            kOp, "W*B must be in [1,65535]");
    require_tensor(q, DType::BF16, kDsaHeadDim, kDsaQueryHeads, width, rows, kOp,
                   "q must be aligned contiguous BF16 [256,16,W,B]");
    require_tensor(out, DType::BF16, kDsaHeadDim, kDsaQueryHeads, width, rows, kOp,
                   "out must be aligned contiguous BF16 [256,16,W,B]");
    require_tensor(selected_ids, DType::I32, selected_slots, width, rows, 1, kOp,
                   "selected_ids must be aligned contiguous I32 [S,W,B]");
    require_tensor(selected_count, DType::I32, width, rows, 1, 1, kOp,
                   "selected_count must be aligned contiguous I32 [W,B]");
    require_tensor(lanes, DType::I32, rows, 1, 1, 1, kOp,
                   "lanes must be aligned contiguous I32 [B]");
    require_disjoint({&q, &selected_ids, &selected_count, &lanes, &out}, kOp,
                     "inputs and out must be disjoint");
    for (const Tensor* tensor :
         std::initializer_list<const Tensor*>{&q, &selected_ids, &selected_count, &lanes, &out}) {
        require_disjoint_from_state(*tensor, state, kOp, "tensors must be disjoint from the state");
    }
    const std::int32_t queries = width * rows;
    // The kernel reads only the lanes of its columns; the slots of attention are the listed ids.
    const detail::DsaColumns columns{nullptr, static_cast<const std::int32_t*>(lanes.data), width,
                                     rows};
    const WorkspaceArena::Scope scope = workspace.scope();
    detail::SparseAttentionWorkspace scratch{};
    const std::int32_t splits = detail::sparse_attention_splits(1, queries, selected_slots);
    if (splits > 1) {
        scratch.accumulators = static_cast<float*>(
            workspace.alloc(DType::FP32, {kDsaHeadDim, splits, kDsaQueryHeads, queries}).data);
        scratch.stats = static_cast<float*>(
            workspace.alloc(DType::FP32, {2, splits, kDsaQueryHeads, queries}).data);
    }
    detail::dsa_selected_attention_launch(
        bf16_data(q), static_cast<const std::int32_t*>(selected_ids.data),
        static_cast<const std::int32_t*>(selected_count.data), columns, planes, selected_slots,
        static_cast<std::uint16_t*>(out.data), scratch, stream);
}

} // namespace ninfer::ops
