// ninfer::ops - clamped_relu2 wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/clamped_relu2.h"

#include "ops/launcher/clamped_relu2.h"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {

void clamped_relu2(Tensor& x, cudaStream_t stream) {
    if (x.dtype != DType::BF16) { throw std::invalid_argument("clamped_relu2: x must be BF16"); }
    std::int64_t elements = 1;
    for (int d = 0; d < 4; ++d) {
        if (x.ne[d] < 1) { throw std::invalid_argument("clamped_relu2: extents must be positive"); }
        if (elements > std::numeric_limits<std::int64_t>::max() / x.ne[d]) {
            throw std::invalid_argument("clamped_relu2: element count overflows int64");
        }
        elements *= x.ne[d];
    }
    if (elements % 8 != 0) {
        throw std::invalid_argument("clamped_relu2: element count must be a multiple of 8");
    }
    if (!x.is_contiguous() || x.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(x.data) % 16) != 0) {
        throw std::invalid_argument(
            "clamped_relu2: x must be contiguous, non-null and 16-byte aligned");
    }
    detail::clamped_relu2_launch(static_cast<std::uint16_t*>(x.data), elements / 8, stream);
}

} // namespace ninfer::ops
