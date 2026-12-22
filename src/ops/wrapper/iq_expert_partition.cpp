// ninfer::ops - DeepSeek-V4.1-Flash expert partition and prefill-route Op wrappers: validate
// parameters and dispatch to the launcher. Host-compiled; never includes the kernel code.
#include "ninfer/ops/iq_expert_partition.h"

#include "core/expert_mailbox_protocol.h"
#include "ninfer/ops/iq_clamped_experts.h"
#include "ops/common/i8g32_activation_check.h"
#include "ops/common/partial_check.h"
#include "ops/launcher/iq_expert_partition.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {

namespace {

void require(bool condition, const char* op, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool aligned(const void* ptr) {
    return ptr != nullptr && (reinterpret_cast<std::uintptr_t>(ptr) % 16) == 0;
}

bool is_tensor(const Tensor& t, DType dtype, std::int32_t ne0, std::int32_t ne1) {
    return t.dtype == dtype && t.ne[0] == ne0 && t.ne[1] == ne1 && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.is_contiguous() && aligned(t.data);
}

bool overlaps(const Tensor& a, const Tensor& b, std::size_t b_bytes) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin <= b_begin ? b_begin - a_begin < a.bytes() : a_begin - b_begin < b_bytes;
}

bool overlaps(const Tensor& a, const Tensor& b) { return overlaps(a, b, b.bytes()); }

// A column slice still strides across the original group's capacity. Its address range extends
// through the last group's last live column, beyond Tensor::bytes() for a padded layout.
std::size_t activation_span_bytes(const Tensor& plane, const char* op) {
    const auto columns_bytes = static_cast<std::size_t>(plane.ne[1]) * plane.nb[1];
    const auto stride        = static_cast<std::size_t>(plane.nb[2]);
    const auto last_group    = static_cast<std::size_t>(plane.ne[2] - 1);
    require(last_group <= (std::numeric_limits<std::size_t>::max() - columns_bytes) / stride, op,
            "activation address range overflows");
    return last_group * stride + columns_bytes;
}

constexpr std::int32_t kGroups = kIqExpertHidden / detail::kI8G32GroupRows;
static_assert(kIqExpertHidden == kExpertActivationBytes);

Tensor mixed_record_costs(const IqPairRoundCost& cost) {
    return {const_cast<std::uint32_t*>(cost.mixed_record_ns), DType::I32, {3, kIqExpertsPerLayer}};
}

void validate_pair_cost(const IqPairRoundCost& cost, const char* op) {
    if (cost.mixed_record_ns != nullptr) {
        require(aligned(cost.mixed_record_ns) && cost.host_extra_record_ns == 0 &&
                    cost.primary.column_ns > 0 && cost.hot.column_ns > 0 && cost.cold.column_ns > 0,
                op,
                "mixed cost requires aligned per-record service, positive link cost and no tail");
        return;
    }
    for (const auto& side : {cost.primary, cost.hot, cost.cold}) {
        require(side.column_ns > 0 && side.column_ns <= kIqPairMaxColumnNs && side.record_ns > 0 &&
                    side.record_ns <= kIqPairMaxServiceNs && side.fixed_ns <= kIqPairMaxServiceNs,
                op, "costs out of bounds");
    }
    require(cost.host_extra_record_ns <= kIqPairMaxServiceNs, op, "host cost out of bounds");
}

std::array<Tensor, 4> validate_mailboxes(const IqPairMailbox& banks, std::uint32_t layer,
                                         std::int32_t tokens, const char* op) {
    require(tokens >= 1 && tokens <= kIqPartitionMaxTokens, op, "T must be in [1,128]");
    require(banks[0].view.control != banks[1].view.control &&
                banks[0].view.failure != banks[1].view.failure &&
                (banks[0].view.cuda_times == nullptr ||
                 banks[0].view.cuda_times != banks[1].view.cuda_times),
            op, "the two banks need independent control, failure and timestamp lines");
    for (const auto& bank : banks) {
        const auto& view = bank.view;
        require(view.ring == ExpertDecodeRing::Primary &&
                    expert_mailbox_geometry_valid(view.geometry) && layer < view.geometry.layers &&
                    view.geometry.routes == kIqExpertRoutesPerToken &&
                    view.geometry.scale_bytes == kGroups * sizeof(float) &&
                    view.geometry.result_bytes == kIqExpertHidden * sizeof(ExpertDecodeResult) &&
                    view.capacity >= static_cast<std::uint32_t>(tokens) &&
                    view.capacity <= kIqPartitionMaxTokens,
                op, "each bank needs an IQ primary slot of capacity T..128 at this layer");
        require(aligned(bank.map) && aligned(bank.count), op, "unaligned map or count");
    }
    const std::array scratch{
        Tensor(banks[0].map, DType::I32, {tokens}), Tensor(banks[0].count, DType::I32, {1}),
        Tensor(banks[1].map, DType::I32, {tokens}), Tensor(banks[1].count, DType::I32, {1})};
    for (std::size_t i = 0; i < scratch.size(); ++i) {
        for (std::size_t j = i + 1; j < scratch.size(); ++j) {
            require(!overlaps(scratch[i], scratch[j]), op, "bank maps and counts must be disjoint");
        }
    }
    return scratch;
}

} // namespace

void iq_pair_round_partition(const Tensor& expert_ids, const Tensor& eligibility,
                             const IqPairRoundCost& cost, Tensor& partition, cudaStream_t stream) {
    constexpr const char* kOp = "iq_pair_round_partition";
    const auto tokens         = expert_ids.ne[1];
    require(tokens >= 1 && tokens <= kIqPartitionMaxTokens &&
                is_tensor(expert_ids, DType::I32, kIqExpertRoutesPerToken, tokens),
            kOp, "expert_ids must be aligned contiguous I32 [6,T], 1 <= T <= 128");
    require(is_tensor(eligibility, DType::I32, kIqPairMaskStrideWords, kIqPairEligibilityPlanes),
            kOp, "eligibility must be aligned contiguous I32 [12,6]");
    require(is_tensor(partition, DType::I32, kIqPairMaskStrideWords, kIqPairPartitionPlanes), kOp,
            "partition must be aligned contiguous I32 [12,3]");
    require(!overlaps(partition, expert_ids) && !overlaps(partition, eligibility), kOp,
            "the output must be disjoint from both inputs");
    validate_pair_cost(cost, kOp);
    if (cost.mixed_record_ns != nullptr) {
        require(!overlaps(partition, mixed_record_costs(cost)), kOp,
                "partition output must be disjoint from mixed record service");
    }
    detail::iq_pair_round_partition_launch(static_cast<const std::int32_t*>(expert_ids.data),
                                           static_cast<const std::uint32_t*>(eligibility.data),
                                           cost, static_cast<std::uint32_t*>(partition.data),
                                           tokens, stream);
}

namespace {

struct PairRouter {
    const Tensor& logits;
    const Tensor& bias;
    float scale;
    std::int32_t width;
};

void publish_pair(const I8G32Activation& x, const Tensor& expert_ids, const Tensor& route_weights,
                  const IqPairMailboxDispatch& dispatch, const IqPairMailbox& banks,
                  std::uint32_t layer, cudaStream_t stream, const PairRouter* router) {
    const char* const kOp = router == nullptr ? "iq_pair_mailbox_publish" : "iq_pair_route_publish";
    const auto tokens     = detail::validate_i8g32_activation(x, kIqExpertHidden, kOp);
    const auto scratch    = validate_mailboxes(banks, layer, tokens, kOp);
    require(is_tensor(expert_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(route_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [6,T]");
    const auto codes_bytes      = activation_span_bytes(x.codes, kOp);
    const auto params_bytes     = activation_span_bytes(x.group_params, kOp);
    const auto check_activation = [&](const Tensor& output) {
        require(!overlaps(output, x.codes, codes_bytes) &&
                    !overlaps(output, x.group_params, params_bytes),
                kOp, "outputs must be disjoint from activations");
    };
    detail::IqPairRouteSelection selection{};
    if (router != nullptr) {
        require(tokens <= kIqPairRouteMaxTokens, kOp, "T must be in [1,8]");
        const auto stride = router->logits.ne[0];
        require((stride == kIqCoreExpertsPerLayer || stride == kIqCodeExpertsPerLayer ||
                 stride == kIqExpertsPerLayer) &&
                    router->width >= kIqMinExpertsPerLayer && router->width <= stride &&
                    is_tensor(router->logits, DType::FP32, stride, tokens) &&
                    is_tensor(router->bias, DType::FP32, stride, 1) && std::isfinite(router->scale),
                kOp, "expected aligned FP32 logits [S,T], bias [S], valid width and finite scale");
        require(!overlaps(expert_ids, route_weights), kOp, "ids and weights must be disjoint");
        for (const Tensor* output : {&expert_ids, &route_weights}) {
            check_activation(*output);
            require(!overlaps(*output, router->logits) && !overlaps(*output, router->bias), kOp,
                    "rank outputs must be disjoint from logits and bias");
        }
        selection = {static_cast<const float*>(router->logits.data),
                     static_cast<const float*>(router->bias.data),
                     router->scale,
                     static_cast<std::int32_t*>(expert_ids.data),
                     static_cast<float*>(route_weights.data),
                     stride,
                     router->width};
    }
    const auto check_inputs = [&](const Tensor& output) {
        check_activation(output);
        require(!overlaps(output, expert_ids) && !overlaps(output, route_weights), kOp,
                "outputs must be disjoint from ids and weights");
        require(router == nullptr ||
                    (!overlaps(output, router->logits) && !overlaps(output, router->bias)),
                kOp, "outputs must be disjoint from logits and bias");
    };
    const auto check_dispatch_input = [&](const Tensor& input) {
        require(router == nullptr ||
                    (!overlaps(input, expert_ids) && !overlaps(input, route_weights)),
                kOp, "rank outputs must be disjoint from dispatch masks");
    };
    for (const auto& panel : scratch) { check_inputs(panel); }

    std::array<const std::uint32_t*, 2> excluded{};
    const std::uint32_t* eligibility = nullptr;
    std::uint32_t* primary           = nullptr;
    IqPairRoundCost cost{};
    if (const auto* mirrors = std::get_if<IqPairMirrorDispatch>(&dispatch)) {
        require(is_tensor(mirrors->eligibility, DType::I32, kIqPairMaskStrideWords,
                          kIqPairEligibilityPlanes),
                kOp, "eligibility must be aligned contiguous I32 [12,6]");
        require(is_tensor(mirrors->primary, DType::I32, kIqExpertMaskWords, 1), kOp,
                "primary must be aligned contiguous I32 [10]");
        validate_pair_cost(mirrors->cost, kOp);
        if (mirrors->cost.mixed_record_ns != nullptr) {
            const auto reads = mixed_record_costs(mirrors->cost);
            check_dispatch_input(reads);
            require(!overlaps(mirrors->primary, reads), kOp,
                    "primary output must be disjoint from mixed record service");
            for (const auto& panel : scratch) {
                require(!overlaps(panel, reads), kOp,
                        "bank maps and counts must be disjoint from mixed record service");
            }
        }
        check_inputs(mirrors->primary);
        check_dispatch_input(mirrors->eligibility);
        require(!overlaps(mirrors->primary, mirrors->eligibility), kOp,
                "primary output must be disjoint from eligibility");
        for (const auto& panel : scratch) {
            require(!overlaps(panel, mirrors->primary) && !overlaps(panel, mirrors->eligibility),
                    kOp, "bank maps and counts must be disjoint from primary and eligibility");
        }
        eligibility = static_cast<const std::uint32_t*>(mirrors->eligibility.data);
        primary     = static_cast<std::uint32_t*>(mirrors->primary.data);
        cost        = mirrors->cost;
    } else {
        const auto& masks = std::get<IqPairDurableMasks>(dispatch).excluded;
        for (std::size_t bank = 0; bank < banks.size(); ++bank) {
            require(is_tensor(masks[bank], DType::I32, kIqExpertMaskWords, 1), kOp,
                    "each exclusion mask must be aligned contiguous I32 [10]");
            check_dispatch_input(masks[bank]);
            for (const auto& panel : scratch) {
                require(!overlaps(panel, masks[bank]), kOp,
                        "bank maps and counts must be disjoint from exclusion masks");
            }
            excluded[bank] = static_cast<const std::uint32_t*>(masks[bank].data);
        }
    }
    detail::iq_pair_mailbox_publish_launch(x, static_cast<const std::int32_t*>(expert_ids.data),
                                           static_cast<const float*>(route_weights.data), selection,
                                           eligibility, cost, primary, excluded, banks, layer,
                                           tokens, stream);
}

} // namespace

void iq_pair_mailbox_publish(const I8G32Activation& x, const Tensor& expert_ids,
                             const Tensor& route_weights, const IqPairMailboxDispatch& dispatch,
                             const IqPairMailbox& banks, std::uint32_t layer, cudaStream_t stream) {
    publish_pair(x, expert_ids, route_weights, dispatch, banks, layer, stream, nullptr);
}

void iq_pair_route_publish(const I8G32Activation& x, const Tensor& logits, const Tensor& bias,
                           float route_scale, Tensor& expert_ids, Tensor& route_weights,
                           const IqPairMailboxDispatch& dispatch, const IqPairMailbox& banks,
                           std::uint32_t layer, cudaStream_t stream, std::int32_t true_width) {
    const PairRouter router{logits, bias, route_scale, true_width == 0 ? logits.ne[0] : true_width};
    publish_pair(x, expert_ids, route_weights, dispatch, banks, layer, stream, &router);
}

void iq_pair_mailbox_acquire_join(const IqPairMailbox& banks, std::uint32_t layer, Tensor& y,
                                  cudaStream_t stream, const std::array<PartialCheck, 2>& checks) {
    constexpr const char* kOp = "iq_pair_mailbox_acquire_join";
    const auto tokens         = y.ne[1];
    const auto scratch        = validate_mailboxes(banks, layer, tokens, kOp);
    require(is_tensor(y, DType::FP32, kIqExpertHidden, tokens), kOp,
            "y must be aligned contiguous FP32 [5120,T]");
    for (const auto& panel : scratch) {
        require(!overlaps(y, panel), kOp, "y must be disjoint from bank maps and counts");
    }
    for (const PartialCheck& check : checks) {
        require(detail::partial_check_valid(check), kOp, "invalid partial check");
    }
    detail::iq_pair_mailbox_acquire_join_launch(banks, layer, static_cast<float*>(y.data), tokens,
                                                checks, stream);
}

void iq_expert_partition(const I8G32Activation& x, const Tensor& expert_ids,
                         const Tensor& route_weights, const Tensor& local_experts,
                         Tensor& routed_local, Tensor& compact_map, Tensor& compact_count,
                         Tensor& compact_codes, Tensor& compact_scales, Tensor& compact_ids,
                         Tensor& compact_weights, cudaStream_t stream) {
    constexpr const char* kOp   = "iq_expert_partition";
    const std::int32_t tokens   = detail::validate_i8g32_activation(x, kIqExpertHidden, kOp);
    const std::int32_t capacity = compact_codes.ne[1];
    require(tokens <= kIqPartitionMaxTokens, kOp, "T exceeds the decode mailbox capacity");
    require(is_tensor(expert_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(route_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [6,T]");
    require(is_tensor(local_experts, DType::I32, kIqExpertMaskWords, 1), kOp,
            "local_experts must be aligned contiguous I32 [10]");
    require(is_tensor(routed_local, DType::I32, kIqExpertMaskWords, 1), kOp,
            "routed_local must be aligned contiguous I32 [10]");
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
                              Tensor& helper_weights, cudaStream_t stream, Tensor* column_map) {
    constexpr const char* kOp = "iq_expert_prefill_routes";
    const std::int32_t tokens = expert_ids.ne[1];
    require(tokens >= 1 && tokens <= kIqExpertsMaxTokens, kOp, "T must be in [1,4096]");
    require(is_tensor(expert_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "expert_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(route_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "route_weights must be aligned contiguous FP32 [6,T]");
    require(is_tensor(local_experts, DType::I32, kIqExpertMaskWords, 1), kOp,
            "local_experts must be aligned contiguous I32 [10]");
    require(is_tensor(helper_ids, DType::I32, kIqExpertRoutesPerToken, tokens), kOp,
            "helper_ids must be aligned contiguous I32 [6,T]");
    require(is_tensor(helper_weights, DType::FP32, kIqExpertRoutesPerToken, tokens), kOp,
            "helper_weights must be aligned contiguous FP32 [6,T]");
    require(!overlaps(helper_ids, helper_weights), kOp, "the outputs must be disjoint");
    if (column_map != nullptr) {
        require(is_tensor(*column_map, DType::I32, tokens, 1), kOp,
                "column_map must be aligned contiguous I32 [T]");
        require(!overlaps(*column_map, helper_ids) && !overlaps(*column_map, helper_weights), kOp,
                "the outputs must be disjoint");
    }
    for (const Tensor* input : {&expert_ids, &route_weights, &local_experts}) {
        require(!overlaps(helper_ids, *input) && !overlaps(helper_weights, *input) &&
                    (column_map == nullptr || !overlaps(*column_map, *input)),
                kOp, "the outputs must be disjoint from every input");
    }
    detail::iq_expert_prefill_routes_launch(
        static_cast<const std::int32_t*>(expert_ids.data),
        static_cast<const float*>(route_weights.data),
        static_cast<const std::uint32_t*>(local_experts.data),
        static_cast<std::int32_t*>(helper_ids.data), static_cast<float*>(helper_weights.data),
        column_map == nullptr ? nullptr : static_cast<std::int32_t*>(column_map->data), tokens,
        stream);
}

void iq_expert_prefill_activation(const I8G32Activation& x, Tensor& codes, Tensor& scales,
                                  cudaStream_t stream) {
    constexpr const char* kOp = "iq_expert_prefill_activation";
    const std::int32_t tokens = detail::validate_i8g32_activation(x, kIqExpertHidden, kOp);
    require(tokens <= kIqExpertsMaxTokens, kOp, "T must be in [1,4096]");
    require(is_tensor(codes, DType::I8, kIqExpertHidden, tokens), kOp,
            "codes must be aligned contiguous I8 [5120,T]");
    require(is_tensor(scales, DType::FP32, kGroups, tokens), kOp,
            "scales must be aligned contiguous FP32 [160,T]");
    require(!overlaps(codes, scales), kOp, "the outputs must be disjoint");
    for (const Tensor* input : {&x.codes, &x.group_params}) {
        require(!overlaps(codes, *input) && !overlaps(scales, *input), kOp,
                "the outputs must be disjoint from the activation");
    }
    detail::iq_expert_prefill_activation_launch(
        static_cast<const std::int8_t*>(x.codes.data), x.codes.nb[2],
        static_cast<const float*>(x.group_params.data),
        x.group_params.nb[2] / static_cast<std::int64_t>(sizeof(float)),
        static_cast<std::int8_t*>(codes.data), static_cast<float*>(scales.data), tokens, stream);
}

void iq_expert_join(const Tensor& remote, const Tensor* compact_map, Tensor& y, cudaStream_t stream,
                    const PartialCheck& check) {
    constexpr const char* kOp  = "iq_expert_join";
    const std::int32_t tokens  = y.ne[1];
    const std::int32_t columns = remote.ne[1];
    require(tokens >= 1 && tokens <= kIqExpertsMaxTokens &&
                is_tensor(y, DType::FP32, kIqExpertHidden, tokens),
            kOp, "y must be aligned contiguous FP32 [5120,T] with T in [1,4096]");
    require(columns >= 1 && is_tensor(remote, DType::BF16, kIqExpertHidden, columns), kOp,
            "remote must be aligned contiguous BF16 [5120,C]");
    require(!overlaps(y, remote), kOp, "y must be disjoint from remote");
    if (compact_map == nullptr) {
        require(columns >= tokens, kOp, "without a map remote needs a column per token");
    } else {
        require(is_tensor(*compact_map, DType::I32, tokens, 1), kOp,
                "compact_map must be aligned contiguous I32 [T]");
        require(!overlaps(y, *compact_map), kOp, "y must be disjoint from the map");
    }
    require(detail::partial_check_valid(check), kOp, "invalid partial check");
    detail::iq_expert_join_launch(
        static_cast<const std::uint16_t*>(remote.data), columns,
        compact_map == nullptr ? nullptr : static_cast<const std::int32_t*>(compact_map->data),
        static_cast<float*>(y.data), tokens, check, stream);
}

void iq_expert_route_counts(const Tensor& expert_ids, Tensor& counts, cudaStream_t stream,
                            const Tensor& offsets) {
    constexpr const char* kOp = "iq_expert_route_counts";
    const std::int32_t tokens = expert_ids.ne[1];
    const std::int32_t layers = expert_ids.ne[2];
    require(expert_ids.dtype == DType::I32 && expert_ids.data != nullptr &&
                expert_ids.ne[0] == kIqExpertRoutesPerToken && expert_ids.ne[3] == 1 &&
                tokens >= 1 && tokens <= kIqExpertsMaxTokens && layers >= 1 && layers <= 64,
            kOp, "expert_ids must be I32 [6,T,L] with T in [1,4096] and L in [1,64]");
    const std::int64_t column_bytes = std::int64_t{kIqExpertRoutesPerToken} * 4;
    require(expert_ids.nb[0] == 4 && expert_ids.nb[1] == column_bytes &&
                expert_ids.nb[2] >= column_bytes * tokens && expert_ids.nb[2] % 4 == 0 &&
                reinterpret_cast<std::uintptr_t>(expert_ids.data) % 4 == 0,
            kOp,
            "each layer's ids must be contiguous [6,T] at a layer stride of at least 24 T "
            "bytes, a multiple of 4");
    const auto stride = counts.ne[0];
    if (offsets.data != nullptr) {
        require(is_tensor(offsets, DType::I32, layers + 1, 1) &&
                    stride >= layers * kIqMinExpertsPerLayer &&
                    stride <= layers * kIqExpertsPerLayer &&
                    is_tensor(counts, DType::I64, stride, 1) && !overlaps(counts, offsets),
                kOp, "invalid compact I64 counts or I32 layer offsets");
    } else {
        require((stride == kIqCoreExpertsPerLayer || stride == kIqCodeExpertsPerLayer ||
                 stride == kIqExpertsPerLayer) &&
                    is_tensor(counts, DType::I64, stride, layers),
                kOp, "counts must be aligned contiguous I64 [192,L], [224,L] or [320,L]");
    }
    const auto ids_begin = reinterpret_cast<std::uintptr_t>(expert_ids.data);
    const auto ids_end =
        ids_begin +
        static_cast<std::uintptr_t>(expert_ids.nb[2]) * static_cast<std::uintptr_t>(layers - 1) +
        static_cast<std::uintptr_t>(column_bytes * tokens);
    const auto counts_begin = reinterpret_cast<std::uintptr_t>(counts.data);
    require(counts_begin >= ids_end || ids_begin >= counts_begin + counts.bytes(), kOp,
            "counts must be disjoint from expert_ids");
    detail::iq_expert_route_counts_launch(static_cast<const std::int32_t*>(expert_ids.data),
                                          expert_ids.nb[2] / 4, tokens, layers, stride,
                                          static_cast<std::int64_t*>(counts.data),
                                          static_cast<const std::int32_t*>(offsets.data), stream);
}

} // namespace ninfer::ops
