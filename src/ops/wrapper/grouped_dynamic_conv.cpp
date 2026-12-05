// ninfer::ops - grouped_dynamic_conv wrapper: validation, projection dispatch, launcher.
#include "ninfer/ops/grouped_dynamic_conv.h"

#include "ninfer/ops/linear.h"
#include "ops/launcher/grouped_dynamic_conv.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_hidden_layout(const Tensor& hidden, const char* label) {
    if (hidden.dtype != DType::BF16) {
        throw std::invalid_argument(std::string("grouped_dynamic_conv: ") + label +
                                    " must be BF16");
    }
    if (!grouped_dynamic_conv_hidden_registered(hidden.ne[0]) || hidden.ne[1] <= 0 ||
        hidden.ne[2] <= 0 || hidden.ne[2] > kGroupedDynamicConvMaxBatch || hidden.ne[3] != 1) {
        throw std::invalid_argument(std::string("grouped_dynamic_conv: ") + label +
                                    " must be BF16 [D,T] or [D,T,B] with D in {5120,2560,2048}");
    }
    if (hidden.ne[2] > 1 && hidden.ne[1] > kGroupedDynamicConvMaxWidthWhenBatched) {
        throw std::invalid_argument("grouped_dynamic_conv: B=2..12 admits T=1..16");
    }
    if (!hidden.is_contiguous() || hidden.data == nullptr) {
        throw std::invalid_argument(std::string("grouped_dynamic_conv: ") + label +
                                    " must be contiguous and non-null");
    }
}

void require_matching_activation(const Tensor& hidden, const Tensor& other, const char* label) {
    require_hidden_layout(other, label);
    for (int d = 0; d < 4; ++d) {
        if (other.ne[d] != hidden.ne[d]) {
            throw std::invalid_argument(std::string("grouped_dynamic_conv: ") + label +
                                        " shape must match hidden");
        }
    }
}

void require_base_kernel(const Tensor& hidden, const Tensor& base_kernel) {
    if (base_kernel.dtype != DType::BF16 || !base_kernel.is_contiguous() ||
        base_kernel.data == nullptr) {
        throw std::invalid_argument("grouped_dynamic_conv: base_kernel must be contiguous BF16");
    }
    if (base_kernel.ne[0] != hidden.ne[0] || base_kernel.ne[1] != 2 || base_kernel.ne[2] != 2 ||
        base_kernel.ne[3] != 1) {
        throw std::invalid_argument("grouped_dynamic_conv: base_kernel must be BF16 [D,2,2]");
    }
}

void require_finish_dynamic(const Tensor& hidden, const Tensor& finish_dynamic, const char* label) {
    if (finish_dynamic.dtype != DType::BF16 || !finish_dynamic.is_contiguous() ||
        finish_dynamic.data == nullptr) {
        throw std::invalid_argument(std::string("grouped_dynamic_conv: ") + label +
                                    " must be contiguous BF16");
    }
    if (finish_dynamic.ne[0] != grouped_dynamic_conv_groups(hidden.ne[0]) ||
        finish_dynamic.ne[1] != 2 || finish_dynamic.ne[2] != hidden.ne[1] ||
        finish_dynamic.ne[3] != hidden.ne[2]) {
        throw std::invalid_argument(std::string("grouped_dynamic_conv: ") + label +
                                    " must be BF16 [D/16,2,T] or [D/16,2,T,B]");
    }
}

void require_disjoint(const Tensor& a, const Tensor& b, const char* message) {
    if (a.data == b.data) { throw std::invalid_argument(message); }
}

// Q4/W8 projections are registered Linear problems only at D=5120; NVFP4 at every width.
bool is_quantized_projection(QType qtype, std::int32_t hidden) {
    return qtype == QType::NVFP4 ||
           (hidden == 5120 && (qtype == QType::Q4G64_F16S || qtype == QType::W8G32_F16S));
}

void require_projection_weight(const Tensor& hidden, const Weight& weight) {
    const std::int32_t width = hidden.ne[0];
    if (weight.n != grouped_dynamic_conv_projection_rows(width) || weight.k != width) {
        throw std::invalid_argument(
            "grouped_dynamic_conv: kernel_projection must be logical [D/4,D]");
    }
    if (weight.qtype == QType::BF16_CTRL) {
        if (weight.layout != QuantLayout::Contiguous ||
            (weight.qdata == nullptr && weight.payload == nullptr)) {
            throw std::invalid_argument(
                "grouped_dynamic_conv: BF16 kernel_projection must be contiguous and non-null");
        }
        return;
    }
    if (!is_quantized_projection(weight.qtype, width) ||
        (weight.qtype != QType::NVFP4 && weight.layout != QuantLayout::RowSplit) ||
        (weight.qtype == QType::NVFP4 && weight.layout != QuantLayout::BlockScaleK16M128x4)) {
        throw std::invalid_argument(
            "grouped_dynamic_conv: kernel_projection must be BF16_CTRL, NVFP4, or (D=5120) Q4/W8 "
            "row-split");
    }
}

std::size_t projection_bytes(std::int32_t hidden, std::int32_t tokens, std::int32_t batch) {
    return static_cast<std::size_t>(grouped_dynamic_conv_projection_rows(hidden)) *
           static_cast<std::size_t>(tokens) * static_cast<std::size_t>(batch) *
           sizeof(std::uint16_t);
}

} // namespace

std::size_t grouped_dynamic_conv_prepare_workspace_capacity_bytes(QType qtype, std::int32_t hidden,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens,
                                                                  std::int32_t batch) {
    if (!grouped_dynamic_conv_hidden_registered(hidden)) {
        throw std::invalid_argument("grouped_dynamic_conv workspace: unregistered hidden width");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens || batch <= 0 ||
        batch > kGroupedDynamicConvMaxBatch ||
        (batch > 1 && max_tokens > kGroupedDynamicConvMaxWidthWhenBatched)) {
        throw std::invalid_argument("grouped_dynamic_conv workspace: invalid token/batch interval");
    }
    std::size_t bytes = projection_bytes(hidden, max_tokens, batch);
    if (qtype == QType::BF16_CTRL) { return bytes; }
    if (!is_quantized_projection(qtype, hidden)) {
        throw std::invalid_argument("grouped_dynamic_conv workspace: unsupported projection qtype");
    }
    bytes += linear_workspace_capacity_bytes(qtype, grouped_dynamic_conv_projection_rows(hidden),
                                             hidden, LinearPolicy::A16Only, min_tokens, max_tokens);
    return bytes;
}

void grouped_dynamic_conv_prepare(const Tensor& hidden, const Tensor& base_kernel,
                                  const Weight& kernel_projection, Tensor& prepared,
                                  Tensor& finish_dynamic, WorkspaceArena& workspace,
                                  cudaStream_t stream) {
    require_hidden_layout(hidden, "hidden");
    require_matching_activation(hidden, prepared, "prepared");
    require_base_kernel(hidden, base_kernel);
    require_finish_dynamic(hidden, finish_dynamic, "finish_dynamic");
    require_projection_weight(hidden, kernel_projection);
    require_disjoint(hidden, prepared, "grouped_dynamic_conv: prepared must not alias hidden");
    require_disjoint(hidden, finish_dynamic,
                     "grouped_dynamic_conv: finish_dynamic must not alias hidden");
    require_disjoint(prepared, finish_dynamic,
                     "grouped_dynamic_conv: prepared must not alias finish_dynamic");
    require_disjoint(prepared, base_kernel,
                     "grouped_dynamic_conv: prepared must not alias base_kernel");

    const std::int32_t width     = hidden.ne[0];
    const std::int32_t tokens    = hidden.ne[1];
    const std::int32_t batch     = hidden.ne[2];
    auto scratch_scope           = workspace.scope();
    const std::size_t proj_bytes = projection_bytes(width, tokens, batch);
    const DeviceSpan proj_span   = workspace.alloc_bytes(proj_bytes);
    Tensor projection(proj_span.data, DType::BF16,
                      {grouped_dynamic_conv_projection_rows(width), tokens * batch});

    Tensor hidden_flat = hidden.view({width, tokens * batch});
    if (kernel_projection.qtype == QType::BF16_CTRL) {
        if (!aligned_to(hidden_flat.data, 16) || !aligned_to(projection.data, 16)) {
            throw std::invalid_argument(
                "grouped_dynamic_conv: hidden/projection scratch must be 16-byte aligned");
        }
        detail::grouped_dynamic_conv_bf16_gemv_launch(hidden_flat, kernel_projection, projection,
                                                      stream);
    } else {
        ops::linear_packed_sequences(hidden_flat, kernel_projection, projection, stream, tokens);
    }
    detail::grouped_dynamic_conv_prepare_launch(hidden, base_kernel, projection, prepared,
                                                finish_dynamic, stream);
}

void grouped_dynamic_conv_finish(const Tensor& hidden, const Tensor& base_kernel,
                                 const Tensor& finish_dynamic, Tensor& out, cudaStream_t stream) {
    require_hidden_layout(hidden, "hidden");
    require_matching_activation(hidden, out, "out");
    require_base_kernel(hidden, base_kernel);
    require_finish_dynamic(hidden, finish_dynamic, "finish_dynamic");
    require_disjoint(hidden, out, "grouped_dynamic_conv: out must not alias hidden");
    require_disjoint(out, finish_dynamic,
                     "grouped_dynamic_conv: out must not alias finish_dynamic");
    require_disjoint(out, base_kernel, "grouped_dynamic_conv: out must not alias base_kernel");
    detail::grouped_dynamic_conv_finish_launch(hidden, base_kernel, finish_dynamic, out, stream);
}

void grouped_dynamic_conv_finish_residual_rmsnorm(const Tensor& hidden, const Tensor& base_kernel,
                                                  const Tensor& finish_dynamic, Tensor& residual,
                                                  const Tensor& weight, float epsilon, Tensor& out,
                                                  cudaStream_t stream) {
    require_hidden_layout(hidden, "hidden");
    require_matching_activation(hidden, residual, "residual");
    require_matching_activation(hidden, out, "out");
    require_base_kernel(hidden, base_kernel);
    require_finish_dynamic(hidden, finish_dynamic, "finish_dynamic");
    if (weight.dtype != DType::BF16 || !weight.is_contiguous() || weight.data == nullptr ||
        weight.ne[0] != hidden.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 ||
        weight.ne[3] != 1 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
        throw std::invalid_argument(
            "grouped_dynamic_conv_finish_residual_rmsnorm: invalid weight or epsilon");
    }
    const std::array<const Tensor*, 6> operands{&hidden,   &base_kernel, &finish_dynamic,
                                                &residual, &weight,      &out};
    std::array<std::uintptr_t, 6> starts{};
    std::array<std::uintptr_t, 6> ends{};
    for (std::size_t index = 0; index < operands.size(); ++index) {
        starts[index] = reinterpret_cast<std::uintptr_t>(operands[index]->data);
        if (!aligned_to(operands[index]->data, 4)) {
            throw std::invalid_argument(
                "grouped_dynamic_conv_finish_residual_rmsnorm: pointers must be 4-byte aligned");
        }
        const std::size_t bytes = operands[index]->bytes();
        if (starts[index] > std::numeric_limits<std::uintptr_t>::max() - bytes) {
            throw std::overflow_error(
                "grouped_dynamic_conv_finish_residual_rmsnorm: storage interval overflows uintptr");
        }
        ends[index] = starts[index] + bytes;
        for (std::size_t other = 0; other < index; ++other) {
            if (starts[index] < ends[other] && starts[other] < ends[index]) {
                throw std::invalid_argument(
                    "grouped_dynamic_conv_finish_residual_rmsnorm: operands must not overlap");
            }
        }
    }
    detail::grouped_dynamic_conv_finish_residual_rmsnorm_launch(
        hidden, base_kernel, finish_dynamic, residual, weight, epsilon, out, stream);
}

} // namespace ninfer::ops
