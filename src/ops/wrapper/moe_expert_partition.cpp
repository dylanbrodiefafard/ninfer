// ninfer::ops - expert partition and prefill Op wrappers: validate parameters and
// dispatch to the launcher. Host-compiled; never includes the kernel code.
#include "ninfer/ops/moe_expert_partition.h"

#include "ninfer/ops/moe_expert_cache.h"
#include "ninfer/ops/moe_expert_record.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_route.h"
#include "ops/launcher/moe_expert_partition.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

// The helper contract's routing is moe_route's: ten ids per token over 512 experts.
static_assert(kMoeHelperRoutesPerToken == kMoeTopK && kMoeHelperExperts == kMoeExperts &&
              kMoeExpertMaskWords * 32 == kMoeExperts);
static_assert(kNanoMoe.top_k == kMoeHelperRoutesPerToken && kNanoMoe.experts == kMoeHelperExperts);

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

} // namespace

void moe_expert_partition(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                          const Tensor& local_experts, const MoePartitionMirrors* mirrors,
                          Tensor& routed_local, Tensor& compact_map, Tensor& compact_count,
                          Tensor& compact_x, Tensor& compact_ids, Tensor& compact_weights,
                          cudaStream_t stream) {
    constexpr const char* kOp   = "moe_expert_partition";
    const std::int32_t hidden   = x.ne[0];
    const std::int32_t tokens   = x.ne[1];
    const std::int32_t capacity = compact_x.ne[1];
    require(hidden == kFlashNextMoe.hidden || hidden == kNanoMoe.hidden, kOp,
            "x must be BF16 [2560,T] (Flash-Next) or [768,T] (Nano)");
    require(tokens >= 1 && tokens <= kMoeHelperMaxTokens, kOp, "T must be in [1,96]");
    require(is_tensor(x, DType::BF16, hidden, tokens), kOp,
            "x must be aligned contiguous BF16 [H,T]");
    require(is_tensor(expert_ids, DType::I32, kMoeHelperRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [10,T]");
    require(is_tensor(route_weights, DType::FP32, kMoeHelperRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [10,T]");
    require(is_tensor(local_experts, DType::I32, kMoeExpertMaskWords, 1), kOp,
            "local_experts must be aligned contiguous I32 [16]");
    if (mirrors != nullptr) {
        require(is_tensor(mirrors->expert_ptr, DType::I64, kMoeHelperExperts, 1) &&
                    is_tensor(mirrors->host_ptr, DType::I64, kMoeHelperExperts, 1),
                kOp, "expert_ptr and host_ptr must be aligned contiguous I64 [512]");
        const Tensor& activity = mirrors->activity;
        require(activity.dtype == DType::I32 && activity.ne[0] == kMoeMirrorActivityEntries &&
                    activity.ne[1] == 1 && activity.ne[2] == 1 && activity.ne[3] == 1 &&
                    activity.is_contiguous() && activity.data != nullptr &&
                    reinterpret_cast<std::uintptr_t>(activity.data) % sizeof(std::int32_t) == 0,
                kOp, "the mirror activity must be 4-byte aligned contiguous I32 [3]");
        const Tensor& side = mirrors->side;
        require(side.dtype == DType::I32 && side.ne[0] == 1 && side.ne[1] == 1 && side.ne[2] == 1 &&
                    side.ne[3] == 1 && side.data != nullptr &&
                    reinterpret_cast<std::uintptr_t>(side.data) % sizeof(std::int32_t) == 0,
                kOp, "the mirror side must be a 4-byte aligned I32 [1]");
    }
    require(is_tensor(routed_local, DType::I32, kMoeExpertMaskWords, 1), kOp,
            "routed_local must be aligned contiguous I32 [16]");
    require(is_tensor(compact_map, DType::I32, tokens, 1), kOp,
            "compact_map must be aligned contiguous I32 [T]");
    require(is_tensor(compact_count, DType::I32, 1, 1), kOp,
            "compact_count must be aligned contiguous I32 [1]");
    require(capacity >= tokens && is_tensor(compact_x, DType::BF16, hidden, capacity), kOp,
            "compact_x must be aligned contiguous BF16 [H,C] with C >= T");
    require(is_tensor(compact_ids, DType::I32, kMoeHelperRoutesPerToken, capacity), kOp,
            "compact_ids must be aligned contiguous I32 [10,C]");
    require(is_tensor(compact_weights, DType::FP32, kMoeHelperRoutesPerToken, capacity), kOp,
            "compact_weights must be aligned contiguous FP32 [10,C]");
    const Tensor* outputs[] = {&routed_local, &compact_map, &compact_count,
                               &compact_x,    &compact_ids, &compact_weights};
    // The mirror tensors are inputs only when given.
    const std::array<const Tensor*, 8> inputs = {&x,
                                                 &expert_ids,
                                                 &route_weights,
                                                 &local_experts,
                                                 mirrors != nullptr ? &mirrors->expert_ptr
                                                                    : nullptr,
                                                 mirrors != nullptr ? &mirrors->host_ptr : nullptr,
                                                 mirrors != nullptr ? &mirrors->activity : nullptr,
                                                 mirrors != nullptr ? &mirrors->side : nullptr};
    for (std::size_t i = 0; i < std::size(outputs); ++i) {
        for (const Tensor* input : inputs) {
            if (input == nullptr) { continue; }
            require(!overlaps(*outputs[i], *input), kOp, "outputs must be disjoint from inputs");
        }
        for (std::size_t k = i + 1; k < std::size(outputs); ++k) {
            require(!overlaps(*outputs[i], *outputs[k]), kOp, "outputs must be disjoint");
        }
    }
    const std::uint64_t* expert_ptr  = nullptr;
    const std::uint64_t* host_ptr    = nullptr;
    const std::int32_t* mirror_slots = nullptr;
    const std::int32_t* mirror_side  = nullptr;
    if (mirrors != nullptr) {
        expert_ptr   = static_cast<const std::uint64_t*>(mirrors->expert_ptr.data);
        host_ptr     = static_cast<const std::uint64_t*>(mirrors->host_ptr.data);
        mirror_slots = static_cast<const std::int32_t*>(mirrors->activity.data) + kMoeMirrorSlots;
        mirror_side  = static_cast<const std::int32_t*>(mirrors->side.data);
    }
    detail::moe_expert_partition_launch(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::int32_t*>(expert_ids.data),
        static_cast<const float*>(route_weights.data),
        static_cast<const std::uint32_t*>(local_experts.data), expert_ptr, host_ptr, mirror_slots,
        mirror_side, static_cast<std::uint32_t*>(routed_local.data),
        static_cast<std::int32_t*>(compact_map.data),
        static_cast<std::uint32_t*>(compact_count.data),
        static_cast<std::uint16_t*>(compact_x.data), static_cast<std::int32_t*>(compact_ids.data),
        static_cast<float*>(compact_weights.data), hidden, tokens, stream);
}

void moe_expert_partition_paired(const Tensor& ids, const Tensor& weights,
                                 const std::array<MoePairedPartitionPanel, 2>& panels,
                                 cudaStream_t stream) {
    constexpr const char* kOp = "moe_expert_partition_paired";
    const auto tokens         = ids.ne[1];
    require(tokens >= 1 && tokens <= kMoeHelperPersistentMaxTokens, kOp, "T must be in [1,48]");
    require(is_tensor(ids, DType::I32, kMoeHelperRoutesPerToken, tokens) &&
                is_tensor(weights, DType::FP32, kMoeHelperRoutesPerToken, tokens),
            kOp, "routes must be aligned contiguous I32 and FP32 [10,T]");
    detail::MoePairedPartitionOperands operands{};
    const auto& [a, b] = panels;
    const std::array inputs{&ids, &weights, &a.elsewhere, &b.elsewhere};
    const std::array outputs{&a.map, &a.count, &a.source, &a.ids, &a.weights,
                             &b.map, &b.count, &b.source, &b.ids, &b.weights};
    for (std::size_t h = 0; h < panels.size(); ++h) {
        const auto& p = panels.at(h);
        require(is_tensor(p.elsewhere, DType::I32, kMoeExpertMaskWords, 1), kOp,
                "elsewhere must be aligned contiguous I32 [16]");
        require(is_tensor(p.map, DType::I32, tokens, 1) &&
                    is_tensor(p.source, DType::I32, tokens, 1) &&
                    is_tensor(p.count, DType::I32, 1, 1) &&
                    is_tensor(p.ids, DType::I32, kMoeHelperRoutesPerToken, tokens) &&
                    is_tensor(p.weights, DType::FP32, kMoeHelperRoutesPerToken, tokens),
                kOp, "invalid compact output shape, alignment or dtype");
        operands.panels[h] = {static_cast<const std::uint32_t*>(p.elsewhere.data),
                              static_cast<std::int32_t*>(p.map.data),
                              static_cast<std::uint32_t*>(p.count.data),
                              static_cast<std::int32_t*>(p.source.data),
                              static_cast<std::int32_t*>(p.ids.data),
                              static_cast<float*>(p.weights.data)};
    }
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        for (const auto* input : inputs) {
            require(!overlaps(*outputs[i], *input), kOp, "outputs must be disjoint from inputs");
        }
        for (std::size_t j = i + 1; j < outputs.size(); ++j) {
            require(!overlaps(*outputs[i], *outputs[j]), kOp, "outputs must be disjoint");
        }
    }
    detail::moe_expert_partition_paired_launch(static_cast<const std::int32_t*>(ids.data),
                                               static_cast<const float*>(weights.data), operands,
                                               tokens, stream);
}

void moe_expert_prefill_routes(const Tensor& expert_ids, const Tensor& route_weights,
                               const Tensor& local_experts, Tensor& helper_ids,
                               Tensor& helper_weights, cudaStream_t stream) {
    constexpr const char* kOp = "moe_expert_prefill_routes";
    const std::int32_t tokens = expert_ids.ne[1];
    require(tokens >= 1 && tokens <= kMoeMaxTokens, kOp, "T must be in [1,16384]");
    require(is_tensor(expert_ids, DType::I32, kMoeHelperRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [10,T]");
    require(is_tensor(route_weights, DType::FP32, kMoeHelperRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [10,T]");
    require(is_tensor(local_experts, DType::I32, kMoeExpertMaskWords, 1), kOp,
            "local_experts must be aligned contiguous I32 [16]");
    require(is_tensor(helper_ids, DType::I32, kMoeHelperRoutesPerToken, tokens), kOp,
            "helper_ids must be aligned contiguous I32 [10,T]");
    require(is_tensor(helper_weights, DType::FP32, kMoeHelperRoutesPerToken, tokens), kOp,
            "helper_weights must be aligned contiguous FP32 [10,T]");
    require(!overlaps(helper_ids, helper_weights), kOp, "the outputs must be disjoint");
    for (const Tensor* input : {&expert_ids, &route_weights, &local_experts}) {
        require(!overlaps(helper_ids, *input) && !overlaps(helper_weights, *input), kOp,
                "the outputs must be disjoint from every input");
    }
    detail::moe_expert_prefill_routes_launch(static_cast<const std::int32_t*>(expert_ids.data),
                                             static_cast<const float*>(route_weights.data),
                                             static_cast<const std::uint32_t*>(local_experts.data),
                                             static_cast<std::int32_t*>(helper_ids.data),
                                             static_cast<float*>(helper_weights.data), tokens,
                                             stream);
}

void moe_expert_prefill_join(const Tensor& partial, const Tensor& helper, Tensor& y,
                             cudaStream_t stream) {
    constexpr const char* kOp = "moe_expert_prefill_join";
    const std::int32_t tokens = partial.ne[1];
    require(tokens >= 1 && tokens <= kMoeMaxTokens, kOp, "T must be in [1,16384]");
    require(is_tensor(partial, DType::FP32, kMoeHidden, tokens), kOp,
            "partial must be aligned contiguous FP32 [2560,T]");
    require(is_tensor(helper, DType::BF16, kMoeHidden, tokens), kOp,
            "helper must be aligned contiguous BF16 [2560,T]");
    require(is_tensor(y, DType::BF16, kMoeHidden, tokens), kOp,
            "y must be aligned contiguous BF16 [2560,T]");
    for (const Tensor* input : {&partial, &helper}) {
        require(!overlaps(y, *input), kOp, "y must be disjoint from every input");
    }
    detail::moe_expert_prefill_join_launch(static_cast<const float*>(partial.data),
                                           static_cast<const std::uint16_t*>(helper.data),
                                           static_cast<std::uint16_t*>(y.data), tokens, stream);
}

void moe_expert_join(const Tensor& partial, std::span<const MoeHelperPartial> helpers,
                     const Tensor& norm, float eps, Tensor& y, Tensor& nonfinite,
                     cudaStream_t stream) {
    constexpr const char* kOp     = "moe_expert_join";
    constexpr std::int32_t hidden = kNanoMoe.hidden;
    const std::int32_t tokens     = partial.ne[1];
    require(tokens >= 1 && tokens <= kMoeMaxTokens, kOp, "T must be in [1,16384]");
    require(!helpers.empty() && helpers.size() <= std::size_t{kMoeJoinMaxHelpers}, kOp,
            "the join takes one or two helpers");
    require(is_tensor(partial, DType::FP32, hidden, tokens), kOp,
            "partial must be aligned contiguous FP32 [768,T]");
    require(is_tensor(y, DType::BF16, hidden, tokens), kOp,
            "y must be aligned contiguous BF16 [768,T]");
    require(is_tensor(norm, DType::BF16, hidden, 1), kOp,
            "norm must be aligned contiguous BF16 [768]");
    require(eps > 0.0F && std::isfinite(eps), kOp, "eps must be positive and finite");
    require(!overlaps(y, partial) && !overlaps(y, norm), kOp,
            "y must be disjoint from every input");
    require(is_tensor(nonfinite, DType::I32, kMoeJoinMaxHelpers, 1), kOp,
            "nonfinite must be aligned contiguous I32 [2]");
    require(!overlaps(nonfinite, partial) && !overlaps(nonfinite, norm) && !overlaps(nonfinite, y),
            kOp, "nonfinite must be disjoint from every other operand");
    detail::MoeExpertJoinOperands operands;
    operands.nonfinite    = static_cast<std::int32_t*>(nonfinite.data);
    operands.partial      = static_cast<const float*>(partial.data);
    operands.norm         = static_cast<const std::uint16_t*>(norm.data);
    operands.eps          = eps;
    operands.y            = static_cast<std::uint16_t*>(y.data);
    operands.helper_count = static_cast<std::int32_t>(helpers.size());
    for (std::size_t h = 0; h < helpers.size(); ++h) {
        const Tensor& sums          = helpers[h].sums;
        const Tensor& map           = helpers[h].column_of_token;
        const std::int32_t capacity = sums.ne[1];
        require(capacity >= tokens && is_tensor(sums, DType::FP32, hidden, capacity), kOp,
                "a helper's sums must be aligned contiguous FP32 [768,C] with C >= T");
        require(!overlaps(y, sums), kOp, "y must be disjoint from every input");
        require(!overlaps(nonfinite, sums), kOp,
                "nonfinite must be disjoint from every other operand");
        if (map.data != nullptr) {
            require(is_tensor(map, DType::I32, tokens, 1), kOp,
                    "a helper's column map must be aligned contiguous I32 [T]");
            require(!overlaps(y, map), kOp, "y must be disjoint from every input");
            require(!overlaps(nonfinite, map), kOp,
                    "nonfinite must be disjoint from every other operand");
        }
        operands.helpers[h] = {.sums        = static_cast<const float*>(sums.data),
                               .map         = static_cast<const std::int32_t*>(map.data),
                               .last_column = capacity - 1};
    }
    detail::moe_expert_join_launch(operands, tokens, stream);
}

} // namespace ninfer::ops
