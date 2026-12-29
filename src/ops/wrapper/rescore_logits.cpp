// ninfer::ops - rescore_logits wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/rescore_logits.h"

#include "ops/launcher/rescore_logits.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require(bool condition, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string("rescore_logits: ") + what); }
}

void require_matrix(const Tensor& tensor, const char* what) {
    require(tensor.dtype == DType::BF16 && tensor.ne[0] > 0 && tensor.ne[1] > 0 &&
                tensor.ne[2] == 1 && tensor.ne[3] == 1 && tensor.data != nullptr &&
                tensor.is_contiguous() && reinterpret_cast<std::uintptr_t>(tensor.data) % 16 == 0,
            what);
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto first  = reinterpret_cast<std::uintptr_t>(a.data);
    const auto second = reinterpret_cast<std::uintptr_t>(b.data);
    return first < second + b.bytes() && second < first + a.bytes();
}

void require_domain(std::int32_t token_domain, std::int32_t columns) {
    require(token_domain > 0 && token_domain % 32 == 0 && columns > 0,
            "the token domain must be a positive multiple of 32 and the columns positive");
}

} // namespace

std::size_t rescore_logits_workspace_bytes(std::int32_t token_domain, std::int32_t columns) {
    require_domain(token_domain, columns);
    return detail::rescore_workspace_bytes(token_domain, columns);
}

void rescore_logits(const Tensor& x, const Tensor& weight, std::int32_t token_domain,
                    const SamplingConfig* configs, std::int32_t columns_per_config, Tensor& logits,
                    WorkspaceArena& workspace, cudaStream_t stream) {
    require_matrix(x, "x must be a contiguous, aligned BF16 matrix");
    require_matrix(weight, "the weight must be a contiguous, aligned BF16 matrix");
    require_matrix(logits, "the logits must be a contiguous, aligned BF16 matrix");
    require_domain(token_domain, logits.ne[1]);
    require(logits.ne[0] % 8 == 0 && token_domain <= logits.ne[0],
            "the logits' rows must be a multiple of 8 and cover the token domain");
    require(x.ne[0] % 256 == 0 && weight.ne[0] == x.ne[0] && weight.ne[1] == logits.ne[0] &&
                x.ne[1] == logits.ne[1],
            "the shapes of x, weight and logits do not match");
    require(!overlaps(logits, x) && !overlaps(logits, weight), "the logits overlap an input");
    require(configs == nullptr ||
                (columns_per_config > 0 && logits.ne[1] % columns_per_config == 0),
            "the columns per configuration must divide the columns");
    const WorkspaceArena::Scope scope = workspace.scope();
    const DeviceSpan state =
        workspace.alloc_bytes(detail::rescore_workspace_bytes(token_domain, logits.ne[1]));
    detail::rescore_logits_launch(x, weight, token_domain, configs, columns_per_config, logits,
                                  state.data, stream);
}

} // namespace ninfer::ops
