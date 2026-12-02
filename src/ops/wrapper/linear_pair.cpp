#include "ninfer/ops/linear_pair.h"

#include "ninfer/ops/clamped_swiglu.h"
#include "ops/common/i8g32_activation_check.h"
#include "ops/linear/s8/s8_a8_plan.h"
#include "ops/linear_pair/w8/w8_pair_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kRows   = 1024;
constexpr std::int32_t kHidden = 5120;

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_matrix(const Tensor& tensor, std::int32_t rows, std::int32_t cols, const char* label) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != rows || tensor.ne[1] != cols ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("linear_pair: invalid ") + label);
    }
}

void require_weight(const Weight& weight, const char* label) {
    constexpr std::uint64_t payload_bytes =
        static_cast<std::uint64_t>(kRows) * kHidden +
        static_cast<std::uint64_t>(kRows) * (kHidden / 32) * sizeof(std::uint16_t);
    if (weight.qtype != QType::W8G32_F16S || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group != 32 || weight.group_size != 32 ||
        weight.ndim != 2 || weight.n != kRows || weight.k != kHidden || weight.shape[0] != kRows ||
        weight.shape[1] != kHidden || weight.padded_shape[0] != kRows ||
        weight.padded_shape[1] != kHidden || weight.qhigh != nullptr ||
        weight.high_plane_bytes != 0 || weight.payload_bytes < payload_bytes ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 4)) {
        throw std::invalid_argument(std::string("linear_pair: invalid ") + label);
    }
}

void require_nonoverlap(const Tensor& x, const Weight& first_weight, const Weight& second_weight,
                        const Tensor& first_out, const Tensor& second_out) {
    struct Range {
        const void* pointer;
        std::uint64_t bytes;
        const char* label;
    };

    const std::uint64_t cols        = static_cast<std::uint64_t>(x.ne[1]);
    const std::uint64_t k           = static_cast<std::uint64_t>(x.ne[0]);
    const std::uint64_t code_bytes  = 1024u * k;
    const std::uint64_t scale_bytes = 1024u * (k / 32u) * 2u;
    const std::array<Range, 7> ranges{{
        {x.data, k * cols * 2u, "x"},
        {first_out.data, 1024u * cols * 2u, "first output"},
        {second_out.data, 1024u * cols * 2u, "second output"},
        {first_weight.qdata, code_bytes, "first codes"},
        {first_weight.scales, scale_bytes, "first scales"},
        {second_weight.qdata, code_bytes, "second codes"},
        {second_weight.scales, scale_bytes, "second scales"},
    }};
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto first_begin = reinterpret_cast<std::uintptr_t>(ranges[i].pointer);
        const auto first_end   = first_begin + ranges[i].bytes;
        for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            const auto second_begin = reinterpret_cast<std::uintptr_t>(ranges[j].pointer);
            const auto second_end   = second_begin + ranges[j].bytes;
            if (first_begin < second_end && second_begin < first_end) {
                throw std::invalid_argument(std::string("linear_pair: ") + ranges[i].label +
                                            " overlaps " + ranges[j].label);
            }
        }
    }
}

} // namespace

void linear_pair(const Tensor& x, const Weight& first_weight, const Weight& second_weight,
                 Tensor& first_out, Tensor& second_out, cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    require_matrix(x, kHidden, cols, "x");
    require_matrix(first_out, kRows, cols, "first output");
    require_matrix(second_out, kRows, cols, "second output");
    require_weight(first_weight, "first weight");
    require_weight(second_weight, "second weight");
    require_nonoverlap(x, first_weight, second_weight, first_out, second_out);

    detail::w8_pair_dispatch(x, first_weight, second_weight, first_out, second_out, stream);
}

void linear_pair(const I8G32Activation& x, const Weight& first_weight, const Weight& second_weight,
                 Tensor& first_out, Tensor& second_out, cudaStream_t stream) {
    const detail::S8A8Problem first{first_weight.qtype, first_weight.n, first_weight.k, 1};
    const detail::S8A8Problem second{second_weight.qtype, second_weight.n, second_weight.k, 1};
    detail::validate_s8_a8_pair(first, first_weight, first_out, second, second_weight, second_out,
                                x, "linear_pair");
    detail::s8_a8_linear_pair_launch(first, first_weight, first_out, second, second_weight,
                                     second_out, x, stream);
}

std::size_t linear_clamped_swiglu_i8g32_workspace_bytes(std::int32_t max_columns) {
    constexpr auto problem = detail::kQ5kSwiGluProjection;
    static_cast<void>(detail::select_s8_a8_launch(problem, max_columns));
    return max_columns <= detail::kQ5kSwiGluFusedColumns
               ? 0
               : 2 * static_cast<std::size_t>(problem.n) * max_columns * sizeof(float);
}

void linear_clamped_swiglu_i8g32(const I8G32Activation& x, const Weight& gate, const Weight& up,
                                 I8G32Activation& y, DeviceSpan workspace, cudaStream_t stream) {
    constexpr const char* kOp  = "linear_clamped_swiglu_i8g32";
    constexpr auto p           = detail::kQ5kSwiGluProjection;
    const std::int32_t columns = detail::validate_s8_a8_inputs(p, gate, x, kOp);
    static_cast<void>(detail::validate_s8_a8_inputs(p, up, x, kOp));
    if (detail::validate_i8g32_activation(y, p.n, kOp) != columns) {
        throw std::invalid_argument("linear_clamped_swiglu_i8g32: column count differs");
    }
    const auto bytes = linear_clamped_swiglu_i8g32_workspace_bytes(columns);
    if (bytes != 0 && (!aligned_to(workspace.data, 256) || workspace.bytes < bytes)) {
        throw std::invalid_argument(
            "linear_clamped_swiglu_i8g32: insufficient or unaligned scratch");
    }

    struct Range {
        std::uintptr_t start;
        std::uint64_t bytes;
    };

    const auto range = [](const void* ptr, std::uint64_t size) {
        return Range{reinterpret_cast<std::uintptr_t>(ptr), size};
    };
    const auto plane = [&](const Tensor& t) {
        return range(t.data, static_cast<std::uint64_t>(t.nb[2]) * (t.ne[2] - 1) +
                                 static_cast<std::uint64_t>(t.nb[1]) * t.ne[1]);
    };
    const std::array reads{plane(x.codes), plane(x.group_params),
                           range(gate.qdata, gate.payload_bytes),
                           range(up.qdata, up.payload_bytes)};
    const std::array writes{plane(y.codes), plane(y.group_params), range(workspace.data, bytes)};
    const auto overlaps = [](Range a, Range b) {
        return a.bytes > 0 && b.bytes > 0 &&
               (a.start <= b.start ? b.start - a.start < a.bytes : a.start - b.start < b.bytes);
    };
    for (std::size_t i = 0; i < writes.size(); ++i) {
        for (const Range r : reads) {
            if (overlaps(writes[i], r)) {
                throw std::invalid_argument("linear_clamped_swiglu_i8g32: write overlaps an input");
            }
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (overlaps(writes[i], writes[j])) {
                throw std::invalid_argument("linear_clamped_swiglu_i8g32: writes overlap");
            }
        }
    }
    if (bytes == 0) {
        detail::s8_a8_clamped_swiglu_launch(gate, up, x, y, stream);
        return;
    }
    auto* scratch = static_cast<std::byte*>(workspace.data);
    Tensor g(scratch, DType::FP32, {p.n, columns});
    Tensor u(scratch + bytes / 2, DType::FP32, {p.n, columns});
    detail::s8_a8_linear_pair_launch(p, gate, g, p, up, u, x, stream);
    clamped_swiglu_i8g32(g, u, y, stream);
}

} // namespace ninfer::ops
