// ninfer::ops - sqrt_softplus_route wrapper: public contract validation.
#include "ninfer/ops/sqrt_softplus_route.h"

#include "ops/launcher/sqrt_softplus_route.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool dense(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1) {
    return t.dtype == dtype && t.ne[0] == n0 && t.ne[1] == n1 && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.data != nullptr && t.is_contiguous() &&
           (reinterpret_cast<std::uintptr_t>(t.data) % 16) == 0;
}

bool overlap(const Tensor& a, const Tensor& b) {
    const auto* a0 = static_cast<const unsigned char*>(a.data);
    const auto* b0 = static_cast<const unsigned char*>(b.data);
    return a0 < b0 + b.bytes() && b0 < a0 + a.bytes();
}

} // namespace

void sqrt_softplus_route(const Tensor& logits, const Tensor& bias, float route_scale, Tensor& ids,
                         Tensor& weights, cudaStream_t stream, const Tensor& positions,
                         std::int32_t true_width) {
    const std::int32_t stride  = logits.ne[0];
    const std::int32_t experts = true_width == 0 ? stride : true_width;
    const std::int32_t columns = logits.ne[1];
    const std::int32_t top_k   = ids.ne[0];
    if (experts < 1 || experts > stride || stride > kSqrtSoftplusMaxExperts || columns < 1 ||
        columns > (1 << 20) || top_k < 1 || top_k > kSqrtSoftplusMaxTopK || top_k > experts) {
        throw std::invalid_argument("sqrt_softplus_route: unsupported E, K or T");
    }
    if (!dense(logits, DType::FP32, stride, columns) || !dense(bias, DType::FP32, stride, 1) ||
        !dense(ids, DType::I32, top_k, columns) || !dense(weights, DType::FP32, top_k, columns)) {
        throw std::invalid_argument(
            "sqrt_softplus_route: tensors must be contiguous, 16-byte aligned and shaped");
    }
    if (positions.data != nullptr && !dense(positions, DType::I32, columns, 1)) {
        throw std::invalid_argument(
            "sqrt_softplus_route: positions must be contiguous 16-byte aligned I32 [T]");
    }
    if (!std::isfinite(route_scale)) {
        throw std::invalid_argument("sqrt_softplus_route: route_scale must be finite");
    }
    if (overlap(ids, logits) || overlap(weights, logits) || overlap(ids, weights) ||
        overlap(ids, bias) || overlap(weights, bias) ||
        (positions.data != nullptr && (overlap(ids, positions) || overlap(weights, positions)))) {
        throw std::invalid_argument("sqrt_softplus_route: outputs must be disjoint");
    }
    detail::sqrt_softplus_route_launch(logits, bias, route_scale, ids, weights, positions, experts,
                                       stream);
}

} // namespace ninfer::ops
