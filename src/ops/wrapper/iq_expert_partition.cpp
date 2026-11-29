// ninfer::ops - DeepSeek-V4.1-Flash expert partition and prefill-route Op wrappers: validate
// parameters and dispatch to the launcher. Host-compiled; never includes the kernel code.
#include "ninfer/ops/iq_expert_partition.h"

#include "ninfer/ops/iq_clamped_experts.h"
#include "ops/common/i8g32_activation_check.h"
#include "ops/launcher/iq_expert_partition.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

namespace {

void require(bool condition, const char* op, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool is_tensor(const Tensor& t, DType dtype, std::int32_t ne0, std::int32_t ne1) {
    return t.dtype == dtype && t.ne[0] == ne0 && t.ne[1] == ne1 && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.is_contiguous() && t.data != nullptr &&
           (reinterpret_cast<std::uintptr_t>(t.data) % 16) == 0;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

constexpr std::int32_t kGroups = kIqExpertHidden / detail::kI8G32GroupRows;

} // namespace

void iq_expert_partition(const I8G32Activation& x, const Tensor& expert_ids,
                         const Tensor& route_weights, const Tensor& local_experts,
                         Tensor& routed_local, Tensor& compact_map, Tensor& compact_count,
                         Tensor& compact_codes, Tensor& compact_scales, Tensor& compact_ids,
                         Tensor& compact_weights, cudaStream_t stream) {
    constexpr const char* kOp   = "iq_expert_partition";
    const std::int32_t tokens   = detail::validate_i8g32_activation(x, kIqExpertHidden, kOp);
    const std::int32_t capacity = compact_codes.ne[1];
    require(tokens <= kIqPartitionMaxTokens, kOp, "T must be in [1,96]");
    require(is_tensor(expert_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(route_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [6,T]");
    require(is_tensor(local_experts, DType::I32, kIqExpertMaskWords, 1), kOp,
            "local_experts must be aligned contiguous I32 [6]");
    require(is_tensor(routed_local, DType::I32, kIqExpertMaskWords, 1), kOp,
            "routed_local must be aligned contiguous I32 [6]");
    require(is_tensor(compact_map, DType::I32, tokens, 1), kOp,
            "compact_map must be aligned contiguous I32 [T]");
    require(is_tensor(compact_count, DType::I32, 1, 1), kOp,
            "compact_count must be aligned contiguous I32 [1]");
    require(capacity >= tokens && is_tensor(compact_codes, DType::I8, kIqExpertHidden, capacity),
            kOp, "compact_codes must be aligned contiguous I8 [5120,C] with C >= T");
    require(is_tensor(compact_scales, DType::FP32, kGroups, capacity), kOp,
            "compact_scales must be aligned contiguous FP32 [160,C]");
    require(is_tensor(compact_ids, DType::I32, kIqExpertRoutesPerToken, capacity), kOp,
            "compact_ids must be aligned contiguous I32 [6,C]");
    require(is_tensor(compact_weights, DType::FP32, kIqExpertRoutesPerToken, capacity), kOp,
            "compact_weights must be aligned contiguous FP32 [6,C]");
    const Tensor* outputs[] = {&routed_local,   &compact_map, &compact_count,  &compact_codes,
                               &compact_scales, &compact_ids, &compact_weights};
    const Tensor* inputs[]  = {&x.codes, &x.group_params, &expert_ids, &route_weights,
                               &local_experts};
    for (std::size_t i = 0; i < std::size(outputs); ++i) {
        for (const Tensor* input : inputs) {
            require(!overlaps(*outputs[i], *input), kOp, "outputs must be disjoint from inputs");
        }
        for (std::size_t k = i + 1; k < std::size(outputs); ++k) {
            require(!overlaps(*outputs[i], *outputs[k]), kOp, "outputs must be disjoint");
        }
    }
    detail::iq_expert_partition_launch(
        static_cast<const std::int8_t*>(x.codes.data), x.codes.nb[2],
        static_cast<const float*>(x.group_params.data),
        x.group_params.nb[2] / static_cast<std::int64_t>(sizeof(float)),
        static_cast<const std::int32_t*>(expert_ids.data),
        static_cast<const float*>(route_weights.data),
        static_cast<const std::uint32_t*>(local_experts.data),
        static_cast<std::uint32_t*>(routed_local.data),
        static_cast<std::int32_t*>(compact_map.data),
        static_cast<std::uint32_t*>(compact_count.data),
        static_cast<std::int8_t*>(compact_codes.data), static_cast<float*>(compact_scales.data),
        static_cast<std::int32_t*>(compact_ids.data), static_cast<float*>(compact_weights.data),
        tokens, stream);
}

void iq_expert_prefill_routes(const Tensor& expert_ids, const Tensor& route_weights,
                              const Tensor& local_experts, Tensor& helper_ids,
                              Tensor& helper_weights, cudaStream_t stream) {
    constexpr const char* kOp = "iq_expert_prefill_routes";
    const std::int32_t tokens = expert_ids.ne[1];
    require(tokens >= 1 && tokens <= kIqExpertsMaxTokens, kOp, "T must be in [1,4096]");
    require(is_tensor(expert_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(route_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [6,T]");
    require(is_tensor(local_experts, DType::I32, kIqExpertMaskWords, 1), kOp,
            "local_experts must be aligned contiguous I32 [6]");
    require(is_tensor(helper_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "helper_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(helper_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "helper_weights must be aligned contiguous FP32 [6,T]");
    require(!overlaps(helper_ids, helper_weights), kOp, "the outputs must be disjoint");
    for (const Tensor* input : {&expert_ids, &route_weights, &local_experts}) {
        require(!overlaps(helper_ids, *input) && !overlaps(helper_weights, *input), kOp,
                "the outputs must be disjoint from every input");
    }
    detail::iq_expert_prefill_routes_launch(static_cast<const std::int32_t*>(expert_ids.data),
                                            static_cast<const float*>(route_weights.data),
                                            static_cast<const std::uint32_t*>(local_experts.data),
                                            static_cast<std::int32_t*>(helper_ids.data),
                                            static_cast<float*>(helper_weights.data), tokens,
                                            stream);
}

} // namespace ninfer::ops
