// ninfer::ops - grouped_linear wrapper: public contract validation and launch.
#include "ninfer/ops/grouped_linear.h"

#include "ops/linear/s8/s8_a8_plan.h"

#include <stdexcept>

namespace ninfer::ops {

void grouped_linear(const I8G32Activation& x, const Weight& w, std::int32_t groups, Tensor& out,
                    cudaStream_t stream) {
    if (groups <= 1) { throw std::invalid_argument("grouped_linear: groups must exceed one"); }
    const detail::S8A8Problem problem{w.qtype, w.n, w.k, groups};
    detail::validate_s8_a8_call(problem, w, x, out, "grouped_linear");
    detail::s8_a8_linear_launch(problem, w, x, out, stream);
}

} // namespace ninfer::ops
