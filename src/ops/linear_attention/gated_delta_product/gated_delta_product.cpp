#include "ninfer/ops/gated_delta_product.h"

#include "ops/linear_attention/gated_delta_product/launch.h"

#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>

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
    if (states.dtype != DType::FP32 || states.ne[0] != kGdpKeyDim || states.ne[1] != kGdpValueDim ||
        states.ne[2] != heads || states.ne[3] <= 0 || !states.is_contiguous() ||
        states.data == nullptr) {
        reject("states must be contiguous FP32 [128,64,H,Slots]");
    }
    require(initial_state_slots, DType::I32, batch, 1, 1, 1, "initial_state_slots");
    require(snapshot_base_slots, DType::I32, batch, 1, 1, 1, "snapshot_base_slots");
    // The two selectors are read-only and may be one tensor (a lane snapshotting into its own
    // initial slot); every other pair is disjoint.
    require_disjoint({&q, &k, &v, &g, &beta, &states, &initial_state_slots, &out});
    require_disjoint({&q, &k, &v, &g, &beta, &states, &snapshot_base_slots, &out});
    detail::gated_delta_product::launch_recurrent_snapshot(
        q, k, v, g, beta, states, initial_state_slots, snapshot_base_slots, out, stream);
}

} // namespace ninfer::ops
