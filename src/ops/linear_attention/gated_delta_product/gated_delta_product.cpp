#include "ninfer/ops/gated_delta_product.h"

#include "ops/linear_attention/gated_delta_product/launch.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops {
namespace {

[[noreturn]] void reject(const std::string& message) {
    throw std::invalid_argument("gated_delta_product: " + message);
}

void require(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2,
             std::int32_t n3, const char* name) {
    if (t.dtype != dtype) { reject(std::string(name) + " has the wrong dtype"); }
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        reject(std::string(name) + " has the wrong shape");
    }
    if (!t.is_contiguous() || t.data == nullptr) {
        reject(std::string(name) + " must be contiguous with non-null data");
    }
}

// Byte ranges of contiguous tensors.
bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

// Rejects any overlapping pair among `tensors`.
void require_disjoint(std::initializer_list<const Tensor*> tensors) {
    for (auto i = tensors.begin(); i != tensors.end(); ++i) {
        for (auto j = std::next(i); j != tensors.end(); ++j) {
            if (overlaps(**i, **j)) { reject("operands overlap"); }
        }
    }
}

// k, v and beta for H heads over `columns` columns; q, g and out carry their own shapes.
void require_token_operands(const Tensor& k, const Tensor& v, const Tensor& beta,
                            std::int32_t heads, std::int32_t columns) {
    require(k, DType::BF16, kGdpKeyDim, kGdpUpdates, heads, columns, "k");
    require(v, DType::BF16, kGdpValueDim, kGdpUpdates, heads, columns, "v");
    require(beta, DType::FP32, kGdpUpdates, heads, columns, 1, "beta");
}

// A slot pool of H heads: contiguous FP32 [128,64,H,Slots].
void require_state_pool(const Tensor& states, std::int32_t heads) {
    if (states.dtype != DType::FP32 || states.ne[0] != kGdpKeyDim || states.ne[1] != kGdpValueDim ||
        states.ne[2] != heads || states.ne[3] <= 0 || !states.is_contiguous() ||
        states.data == nullptr) {
        reject("states must be contiguous FP32 [128,64,H,Slots]");
    }
}

} // namespace

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, const Tensor& state_in, Tensor& state_out, Tensor& out,
                         cudaStream_t stream) {
    const std::int32_t heads  = q.ne[1];
    const std::int32_t tokens = q.ne[2];
    if (heads <= 0 || tokens <= 0) { reject("H and T must be positive"); }
    require(q, DType::BF16, kGdpKeyDim, heads, tokens, 1, "q");
    require_token_operands(k, v, beta, heads, tokens);
    require(g, DType::FP32, heads, tokens, 1, 1, "g");
    require(state_in, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_in");
    require(state_out, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_out");
    require(out, DType::BF16, kGdpValueDim, heads, tokens, 1, "out");
    // state_out is disjoint from state_in or exactly the same storage (the in-place form).
    const bool same_state = state_in.data == state_out.data;
    if (!same_state && overlaps(state_in, state_out)) {
        reject("state_in partially overlaps state_out");
    }
    require_disjoint({&q, &k, &v, &g, &beta, &state_in, &out});
    if (!same_state) { require_disjoint({&q, &k, &v, &g, &beta, &state_out, &out}); }
    detail::gated_delta_product::launch_recurrent(q, k, v, g, beta, state_in, state_out, out,
                                                  stream);
}

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, Tensor& state, Tensor& out, cudaStream_t stream) {
    gated_delta_product(q, k, v, g, beta, state, state, out, stream);
}

void gated_delta_product_snapshot(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, Tensor& states,
                                  const Tensor& initial_state_slots,
                                  const Tensor& snapshot_base_slots, Tensor& out,
                                  cudaStream_t stream) {
    const std::int32_t heads = q.ne[1];
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (heads <= 0 || width <= 0 || batch <= 0 || batch > kGdpSnapshotMaxBatch ||
        (batch > 1 && width > kGdpSnapshotMaxWidth)) {
        reject("unsupported snapshot H/W/B domain");
    }
    const std::int32_t columns = width * batch; // at most 16 x 12 when B > 1
    require(q, DType::BF16, kGdpKeyDim, heads, width, batch, "q");
    require_token_operands(k, v, beta, heads, columns);
    require(g, DType::FP32, heads, width, batch, 1, "g");
    require(out, DType::BF16, kGdpValueDim, heads, width, batch, "out");
    require_state_pool(states, heads);
    require(initial_state_slots, DType::I32, batch, 1, 1, 1, "initial_state_slots");
    require(snapshot_base_slots, DType::I32, batch, 1, 1, 1, "snapshot_base_slots");
    // The two selectors are read-only and may be one tensor (a lane snapshotting into its own
    // initial slot); every other pair is disjoint.
    require_disjoint({&q, &k, &v, &g, &beta, &states, &initial_state_slots, &out});
    require_disjoint({&q, &k, &v, &g, &beta, &states, &snapshot_base_slots, &out});
    detail::gated_delta_product::launch_recurrent_snapshot(
        q, k, v, g, beta, states, initial_state_slots, snapshot_base_slots, out, stream);
}

void gated_delta_product_batch(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                               const Tensor& beta, const Tensor& states,
                               const Tensor& initial_state_slots, Tensor& out,
                               cudaStream_t stream) {
    const std::int32_t heads = q.ne[1];
    const std::int32_t width = q.ne[2];
    const std::int32_t batch = q.ne[3];
    if (heads <= 0 || width <= 0 || width > kGdpSnapshotMaxWidth || batch <= 0 ||
        batch > kGdpSnapshotMaxBatch) {
        reject("unsupported batch H/W/B domain");
    }
    const std::int32_t columns = width * batch; // at most 16 x 12
    require(q, DType::BF16, kGdpKeyDim, heads, width, batch, "q");
    require_token_operands(k, v, beta, heads, columns);
    require(g, DType::FP32, heads, width, batch, 1, "g");
    require(out, DType::BF16, kGdpValueDim, heads, width, batch, "out");
    require_state_pool(states, heads);
    require(initial_state_slots, DType::I32, batch, 1, 1, 1, "initial_state_slots");
    // Only out is written; it overlaps no operand.
    require_disjoint({&q, &out});
    require_disjoint({&k, &out});
    require_disjoint({&v, &out});
    require_disjoint({&g, &out});
    require_disjoint({&beta, &out});
    require_disjoint({&states, &out});
    require_disjoint({&initial_state_slots, &out});
    detail::gated_delta_product::launch_recurrent_batch(q, k, v, g, beta, states,
                                                        initial_state_slots, out, stream);
}

void gated_delta_product_fold(const GdpFoldRecords& records, std::int32_t width,
                              const LinearAttentionStateAllLayersView& states,
                              std::span<const GdpFoldRow> rows, cudaStream_t stream) {
    const LinearAttentionStatePoolSpec& spec = states.spec;
    const std::int32_t heads                 = spec.value_heads;
    if (spec.layers == 0 || heads <= 0 || spec.value_head_dim != kGdpValueDim ||
        spec.key_head_dim != kGdpKeyDim || spec.conv_width != 3 || spec.conv_dtype != DType::BF16 ||
        spec.conv_channels <= 0 || spec.slot_count <= 0) {
        reject("fold states are not a GDP pool");
    }
    if (states.conv_layer0.data == nullptr || states.recurrent_layer0.data == nullptr ||
        states.conv_layer_stride_bytes % static_cast<std::int64_t>(sizeof(std::uint16_t)) != 0 ||
        states.recurrent_layer_stride_bytes % static_cast<std::int64_t>(sizeof(float)) != 0) {
        reject("fold state view is invalid");
    }
    if (width <= 0 || width > kGdpSnapshotMaxWidth) { reject("fold width is out of range"); }
    if (rows.empty() || rows.size() > static_cast<std::size_t>(kGdpFoldMaxRows)) {
        reject("fold row count is out of range");
    }
    const std::int32_t capacity = records.decay.ne[1];
    const auto layers           = static_cast<std::int32_t>(spec.layers);
    require(records.input, DType::BF16, spec.conv_channels, capacity, layers, 1, "input record");
    require(records.key, DType::BF16, kGdpKeyDim * kGdpUpdates * heads, capacity, layers, 1,
            "key record");
    require(records.value, DType::BF16, kGdpValueDim * kGdpUpdates * heads, capacity, layers, 1,
            "value record");
    require(records.decay, DType::FP32, heads, capacity, layers, 1, "decay record");
    require(records.beta, DType::FP32, kGdpUpdates * heads, capacity, layers, 1, "beta record");
    if (capacity < width) { reject("fold records hold fewer columns than one row"); }
    const std::int32_t record_rows = capacity / width;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const GdpFoldRow& row = rows[i];
        if (row.state_slot < 0 || row.state_slot >= spec.slot_count || row.record_row < 0 ||
            row.record_row >= record_rows || row.columns < 0 || row.columns > width) {
            reject("fold row is out of range");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (rows[j].state_slot == row.state_slot) { reject("fold rows repeat a state slot"); }
        }
    }
    // The state planes span every layer from layer 0 at the view's strides.
    const auto plane = [layers](const Tensor& layer0, std::int64_t stride_bytes) {
        return std::pair{reinterpret_cast<std::uintptr_t>(layer0.data),
                         reinterpret_cast<std::uintptr_t>(layer0.data) +
                             static_cast<std::uintptr_t>(stride_bytes) *
                                 static_cast<std::uintptr_t>(layers - 1) +
                             layer0.bytes()};
    };
    const std::array state_planes{
        plane(states.conv_layer0, states.conv_layer_stride_bytes),
        plane(states.recurrent_layer0, states.recurrent_layer_stride_bytes)};
    for (const Tensor* record :
         {&records.input, &records.key, &records.value, &records.decay, &records.beta}) {
        const auto begin = reinterpret_cast<std::uintptr_t>(record->data);
        const auto end   = begin + record->bytes();
        for (const auto& [plane_begin, plane_end] : state_planes) {
            if (begin < plane_end && plane_begin < end) { reject("records overlap the states"); }
        }
    }
    detail::gated_delta_product::launch_fold(records, width, states, rows, stream);
}

} // namespace ninfer::ops
