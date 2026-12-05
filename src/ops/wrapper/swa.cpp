#include "ninfer/ops/swa.h"

#include "core/layout.h"
#include "ops/launcher/swa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHeadDim = 128;
constexpr float kExpectedScale  = 0.08838834764831844055f;

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void validate_context(SwaGeometry geometry, const CyclicKVCacheLayerView& context, const char* op) {
    if (context.num_kv_heads != geometry.kv_heads || context.head_dim != kHeadDim ||
        !swa_window_registered(geometry, context.capacity) ||
        context.padded_capacity < context.capacity || context.lane_capacity <= 0) {
        throw std::invalid_argument(std::string(op) + ": invalid cyclic context");
    }
    if (context.padded_capacity >
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string(op) + ": padded capacity exceeds int32");
    }
    const auto padded = static_cast<std::int32_t>(context.padded_capacity);
    if (context.k.dtype != DType::BF16 || context.v.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": context K/V must be BF16");
    }
    require_shape(context.k, kHeadDim, padded, geometry.kv_heads, context.lane_capacity, op,
                  "context k");
    require_shape(context.v, kHeadDim, padded, geometry.kv_heads, context.lane_capacity, op,
                  "context v");
    require_contiguous_nonnull(context.k, op, "context k");
    require_contiguous_nonnull(context.v, op, "context v");
}

struct PartialWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

// Split-route accumulator storage; ops/kernel/swa.cuh SwaKernelGeometry::PartialType.
DType partial_dtype(SwaGeometry geometry) {
    return geometry == kQwen4DflashSwa ? DType::FP32 : DType::BF16;
}

template <class Allocator>
PartialWorkspace allocate_workspace(Allocator& workspace, SwaGeometry geometry, std::int32_t tokens,
                                    std::int32_t splits, std::int32_t batch_size) {
    return {
        workspace.alloc(partial_dtype(geometry),
                        {kHeadDim, geometry.query_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {geometry.query_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {geometry.query_heads, tokens, splits * batch_size}),
    };
}

// Largest context capacity a geometry admits; the split count never decreases with W.
std::uint32_t largest_window(SwaGeometry geometry) {
    return swa_window_registered(geometry, 4096) ? 4096U : 2048U;
}

} // namespace

std::size_t swa_workspace_capacity_bytes(SwaGeometry geometry, SwaContextExecutionEnvelope envelope,
                                         std::int32_t min_tokens, std::int32_t max_tokens,
                                         std::int32_t batch_size) {
    if (!swa_geometry_registered(geometry)) {
        throw std::invalid_argument("swa workspace: unregistered geometry");
    }
    if (min_tokens < 1 || max_tokens < min_tokens || max_tokens > 16 || batch_size < 1 ||
        batch_size > 12 || envelope.min_context > envelope.max_context ||
        envelope.max_context >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("swa workspace: invalid envelope or token interval");
    }
    // The split count may shrink as T or B grows (Qwen4 splits B=2 rows 64 ways but B=3 rows 32
    // ways), so the partial planes peak at any T of the interval and any B up to batch_size: a
    // compact batch smaller than the sized one must still fit.
    std::size_t capacity = 0;
    for (std::int32_t batch = 1; batch <= batch_size; ++batch) {
        for (std::int32_t tokens = min_tokens; tokens <= max_tokens; ++tokens) {
            const auto plan = detail::swa_resolve_plan(geometry, tokens, batch, envelope,
                                                       largest_window(geometry));
            WorkspaceLayoutBuilder layout;
            (void)allocate_workspace(layout, geometry, tokens, plan.split_capacity, batch);
            capacity = std::max(capacity, layout.peak_bytes(1));
        }
    }
    return capacity;
}

void swa(SwaGeometry geometry, const Tensor& q, const Tensor& query_k, const Tensor& query_v,
         const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes, float scale,
         const CyclicKVCacheLayerView& context, SwaContextExecutionEnvelope envelope,
         WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "swa";
    if (!swa_geometry_registered(geometry)) {
        throw std::invalid_argument("swa: unregistered geometry");
    }
    if (q.dtype != DType::BF16 || query_k.dtype != DType::BF16 || query_v.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("swa: q/k/v/out must be BF16");
    }
    if (positions.dtype != DType::I32 || valid_columns.dtype != DType::I32 ||
        lanes.dtype != DType::I32) {
        throw std::invalid_argument("swa: positions/valid_columns/lanes must be I32");
    }
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    if (tokens < 1 || tokens > 16) {
        throw std::invalid_argument("swa: optimized domain is T=1..16");
    }
    if (batch < 1 || batch > 12) { throw std::invalid_argument("swa: B must be 1..12"); }
    require_shape(q, kHeadDim, geometry.query_heads, tokens, batch, op, "q");
    require_shape(query_k, kHeadDim, geometry.kv_heads, tokens, batch, op, "query k");
    require_shape(query_v, kHeadDim, geometry.kv_heads, tokens, batch, op, "query v");
    require_shape(positions, tokens, batch, 1, 1, op, "positions");
    require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns");
    require_shape(lanes, batch, 1, 1, 1, op, "lanes");
    require_shape(out, kHeadDim, geometry.query_heads, tokens, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(query_k, op, "query k");
    require_contiguous_nonnull(query_v, op, "query v");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(valid_columns, op, "valid columns");
    require_contiguous_nonnull(lanes, op, "lanes");
    require_contiguous_nonnull(out, op, "out");
    validate_context(geometry, context, op);
    if (envelope.min_context > envelope.max_context ||
        envelope.max_context >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("swa: invalid execution envelope");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1e-7f) {
        throw std::invalid_argument("swa: scale must be 1/sqrt(128)");
    }

    auto scope      = workspace.scope();
    const auto plan = detail::swa_resolve_plan(geometry, tokens, batch, envelope, context.capacity);
    PartialWorkspace partial =
        allocate_workspace(workspace, geometry, tokens, plan.split_capacity, batch);
    detail::swa_launch(q, query_k, query_v, positions, valid_columns, lanes, scale, context, plan,
                       partial.acc, partial.m, partial.l, out, stream);
}

} // namespace ninfer::ops
