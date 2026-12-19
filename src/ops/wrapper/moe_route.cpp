// ninfer::ops - moe_route wrapper: implements the public api, validates parameters, and dispatches
// to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/moe_route.h"

#include "ops/launcher/moe_route.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

bool valid(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t tokens) {
    return t.dtype == dtype && t.ne[0] == rows && t.ne[1] == tokens && t.ne[2] == 1 &&
           t.ne[3] == 1 && t.is_contiguous() && t.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(t.data) % 16) == 0;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

// The registered geometry whose control projection has `rows` rows, or null.
const MoeGeometry* geometry_of_control_rows(std::int32_t rows) {
    for (const MoeGeometry* geometry : {&kFlashNextMoe, &kQwen4Moe, &kNanoMoe}) {
        if (geometry->control_rows == rows) { return geometry; }
    }
    return nullptr;
}

} // namespace

void moe_route(const Tensor& logits, const Tensor& router_bias, Tensor& expert_ids,
               Tensor& route_weights, Tensor& shared_scale, const Tensor& valid_columns,
               std::int32_t packed_width, cudaStream_t stream) {
    const std::int32_t tokens     = logits.ne[1];
    const MoeGeometry* const rule = geometry_of_control_rows(logits.ne[0]);
    if (rule == nullptr || tokens < 1 || !valid(logits, DType::FP32, rule->control_rows, tokens)) {
        throw std::invalid_argument(
            "moe_route: logits must be aligned contiguous FP32 [544,T] (Flash-Next), [288,T] "
            "(Qwen4) or [512,T] (Nano), T>0");
    }
    const MoeGeometry& geometry = *rule;
    const bool biased           = geometry.routing == MoeRoutingRule::BiasedSigmoid;
    if (biased ? !valid(router_bias, DType::FP32, geometry.experts, 1)
               : router_bias.data != nullptr) {
        throw std::invalid_argument(
            "moe_route: router_bias must be aligned contiguous FP32 [E] under biased-sigmoid "
            "routing (Nano) and empty under softmax routing");
    }
    const bool shared = geometry.has_shared_expert();
    if (!valid(expert_ids, DType::I32, geometry.top_k, tokens) ||
        !valid(route_weights, DType::FP32, geometry.top_k, tokens) ||
        (shared ? !valid(shared_scale, DType::FP32, tokens, 1) : shared_scale.data != nullptr)) {
        throw std::invalid_argument(
            "moe_route: outputs must be aligned contiguous I32 [k,T], FP32 [k,T] and, with a "
            "shared expert, FP32 [T] (empty without one) with k = 10 (Flash-Next, Nano) or 8 "
            "(Qwen4)");
    }
    const bool packed = valid_columns.data != nullptr;
    if (packed_width < 1 || tokens % packed_width != 0 || (!packed && packed_width != 1) ||
        (packed && !valid(valid_columns, DType::I32, tokens / packed_width, 1))) {
        throw std::invalid_argument(
            "moe_route: valid_columns must be aligned contiguous I32 [T/packed_width], "
            "or empty with packed_width=1; packed_width must divide T");
    }
    const Tensor* const tensors[] = {&logits,        &router_bias,  &expert_ids,
                                     &route_weights, &shared_scale, &valid_columns};
    for (std::size_t i = 0; i < std::size(tensors); ++i) {
        for (std::size_t j = i + 1; j < std::size(tensors); ++j) {
            if (tensors[i]->data != nullptr && tensors[j]->data != nullptr &&
                overlaps(*tensors[i], *tensors[j])) {
                throw std::invalid_argument("moe_route: tensors must be pairwise disjoint");
            }
        }
    }
    detail::moe_route_launch(
        geometry, static_cast<const float*>(logits.data),
        static_cast<const float*>(router_bias.data), static_cast<std::int32_t*>(expert_ids.data),
        static_cast<float*>(route_weights.data), static_cast<float*>(shared_scale.data), tokens,
        static_cast<const std::int32_t*>(valid_columns.data), packed_width, stream);
}

void moe_route_count(const Tensor& expert_ids, Tensor& route_counts, std::int32_t layer,
                     cudaStream_t stream) {
    const MoeGeometry& geometry =
        route_counts.ne[0] == kQwen4Moe.experts ? kQwen4Moe : kFlashNextMoe;
    const std::int32_t tokens = expert_ids.ne[1];
    const std::int32_t layers = route_counts.ne[1];
    if (tokens < 1 || !valid(expert_ids, DType::I32, geometry.top_k, tokens) ||
        std::int64_t{geometry.top_k} * tokens >= (std::int64_t{1} << 31)) {
        throw std::invalid_argument("moe_route_count: expert_ids must be aligned contiguous I32 "
                                    "[k,T] with k = 10 (Flash-Next) or 8 (Qwen4), 0 < k T < 2^31");
    }
    if (layers < 1 || !valid(route_counts, DType::I64, geometry.experts, layers) || layer < 0 ||
        layer >= layers) {
        throw std::invalid_argument("moe_route_count: route_counts must be aligned contiguous I64 "
                                    "[E,L] with E the ids' geometry and layer in [0,L)");
    }
    if (overlaps(expert_ids, route_counts)) {
        throw std::invalid_argument("moe_route_count: tensors must be disjoint");
    }
    detail::moe_route_count_launch(geometry, static_cast<const std::int32_t*>(expert_ids.data),
                                   tokens,
                                   static_cast<std::uint64_t*>(route_counts.data) +
                                       static_cast<std::ptrdiff_t>(layer) * geometry.experts,
                                   stream);
}

} // namespace ninfer::ops
