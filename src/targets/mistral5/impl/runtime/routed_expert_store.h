#pragma once

// Where the forward pass and the KV pool's extents find the routed experts: ExpertResidency without
// a helper, ExpertCacheResidency with one.

#include "targets/mistral5/impl/leaf.h"

#include "core/tensor.h"
#include "ninfer/ops/moe_experts.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// One MoE call's operands for moe_experts: the expert table and, when the call copies records to
// the device, the deferral that names their slots and the event that completes their copies.
struct PreparedExperts {
    Tensor table;
    ops::MoeExpertsDeferral deferral;
    bool deferred = false;

    [[nodiscard]] const ops::MoeExpertsDeferral* deferral_or_null() const noexcept {
        return deferred ? &deferral : nullptr;
    }
};

// Nonowning device rows of the cache's live published generation. The Program binds this view
// before the first draft or trunk read and clears it after the joined round resolves.
class PublishedExpertTable {
public:
    [[nodiscard]] PreparedExperts prepare(std::int32_t layer) const {
        constexpr auto experts = Geometry::moe.experts;
        return {.table    = Tensor(rows_ + static_cast<std::ptrdiff_t>(layer) * experts, DType::I64,
                                   {experts}),
                .deferral = {}};
    }

private:
    friend class ExpertCacheResidency;

    explicit PublishedExpertTable(std::int64_t* rows) : rows_(rows) {}

    std::int64_t* rows_;
};

// What an MoE call is: decode traffic (decode, verification and draft rounds, at most
// kMaxRoundColumns tokens), which decides what stays on the device, or prefill traffic
// (prompt chunks and scoring), which does not.
enum class ExpertTraffic : std::uint8_t { Decode, Prefill };

class RoutedExpertStore {
public:
    virtual ~RoutedExpertStore() = default;

    /**
     * Makes every expert in `expert_ids` (the routed ids of one MoE layer's pass, top_k per column,
     * in any order) readable for routed layer `layer` and returns its moe_experts operands for the
     * calls enqueued on `compute`. Precondition: every earlier moe_experts on `compute` has
     * completed, which holds when the caller has waited for ids that `compute`'s work wrote after
     * them. Throws std::invalid_argument for an id or layer out of range and propagates read and
     * CUDA failures.
     */
    [[nodiscard]] virtual PreparedExperts prepare(std::int32_t layer,
                                                  std::span<const std::int32_t> expert_ids,
                                                  ExpertTraffic traffic, cudaStream_t compute) = 0;

    // Gives up held KV extents, each named once, between rounds or prefill chunks: all those of one
    // request together. KV writes that follow on `compute` come after every use of their slots.
    virtual void reclaim(std::span<const std::int32_t> extents, cudaStream_t compute) = 0;
    // Takes lent extents back, empty. Their earlier KV users are queued on `compute`.
    virtual void return_extents(std::span<const std::int32_t> extents, cudaStream_t compute) = 0;

    RoutedExpertStore(const RoutedExpertStore&)            = delete;
    RoutedExpertStore& operator=(const RoutedExpertStore&) = delete;

protected:
    RoutedExpertStore() = default;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
