// ninfer::ops - grouped_linear wrapper: public contract validation and launch.
#include "ninfer/ops/grouped_linear.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/linear/s8/s8_a8_plan.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

struct ByteRange {
    std::uintptr_t address;
    std::uint64_t bytes;
};

ByteRange activation_range(const Tensor& t) {
    // Only called for validated group-major views. Bound the offsets in device indexing too.
    const auto columns_bytes      = static_cast<std::uint64_t>(t.ne[1]) * t.nb[1];
    const auto stride             = static_cast<std::uint64_t>(t.nb[2]);
    const auto groups_before_last = static_cast<std::uint64_t>(t.ne[2] - 1);
    if (groups_before_last > (std::numeric_limits<std::int64_t>::max() - columns_bytes) / stride) {
        throw std::invalid_argument("grouped_linear I8G32: activation span is too large");
    }
    return {reinterpret_cast<std::uintptr_t>(t.data), groups_before_last * stride + columns_bytes};
}

bool overlaps(ByteRange a, ByteRange b) {
    if (a.bytes == 0 || b.bytes == 0) { return false; }
    return a.address <= b.address ? b.address - a.address < a.bytes
                                  : a.address - b.address < b.bytes;
}

} // namespace

void grouped_linear(const I8G32Activation& x, const Weight& w, std::int32_t groups, Tensor& out,
                    cudaStream_t stream) {
    if (groups <= 1) { throw std::invalid_argument("grouped_linear: groups must exceed one"); }
    const detail::S8A8Problem problem{w.qtype, w.n, w.k, groups};
    detail::validate_s8_a8_call(problem, w, x, out, "grouped_linear");
    detail::s8_a8_linear_launch(problem, w, x, out, stream, I8G32WeightPrologue::Ordered);
}

std::size_t grouped_linear_i8g32_workspace_bytes(std::int32_t columns) {
    static_cast<void>(detail::select_s8_a8_launch(detail::kQ5kGroupedOutput, columns));
    return columns <= detail::kQ5kFusedColumns
               ? 0
               : static_cast<std::size_t>(detail::kQ5kGroupedOutput.n) * columns * sizeof(float);
}

void grouped_linear(const I8G32Activation& x, const Weight& w, std::int32_t groups,
                    I8G32Activation& out, DeviceSpan workspace, cudaStream_t stream,
                    I8G32WeightPrologue prologue) {
    constexpr const char* kOp = "grouped_linear I8G32";
    constexpr auto problem    = detail::kQ5kGroupedOutput;
    if (groups != problem.groups) {
        throw std::invalid_argument("grouped_linear I8G32: expected eight groups");
    }
    const std::int32_t columns = detail::validate_s8_a8_inputs(problem, w, x, kOp);
    if (detail::validate_i8g32_activation(out, problem.n, kOp) != columns) {
        throw std::invalid_argument("grouped_linear I8G32: input and output widths differ");
    }
    const std::size_t bytes = grouped_linear_i8g32_workspace_bytes(columns);
    const auto address      = reinterpret_cast<std::uintptr_t>(workspace.data);
    if (bytes != 0 && (address == 0 || address % 16 != 0 || workspace.bytes < bytes)) {
        throw std::invalid_argument("grouped_linear I8G32: insufficient or unaligned scratch");
    }
    const std::array ranges{activation_range(x.codes),
                            activation_range(x.group_params),
                            ByteRange{reinterpret_cast<std::uintptr_t>(w.qdata), w.payload_bytes},
                            activation_range(out.codes),
                            activation_range(out.group_params),
                            ByteRange{address, bytes}};
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (overlaps(ranges[i], ranges[j])) {
                throw std::invalid_argument("grouped_linear I8G32: operand spans overlap");
            }
        }
    }
    if (bytes == 0) {
        detail::s8_a8_grouped_quantized_launch(w, x, out, stream, prologue);
        return;
    }
    Tensor latent(workspace.data, DType::FP32, {problem.n, columns});
    detail::s8_a8_linear_launch(problem, w, x, latent, stream, prologue);
    i8g32_quantize(latent, out, stream);
}

} // namespace ninfer::ops
