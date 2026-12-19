// ninfer::ops - gdp_control wrapper: implements the public api, validates parameters, and
// dispatches to the launcher. Host-compiled; never includes the kernel header.
#include "ninfer/ops/gdp_control.h"

#include "ops/launcher/gdp_control.h"

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void reject(const char* op, const std::string& message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

// Requires a contiguous, non-null, 4-byte-aligned tensor of exactly this dtype and shape.
void require(const char* op, const Tensor& t, DType dtype, std::initializer_list<std::int64_t> ne,
             const char* name) {
    std::int64_t extents[4] = {1, 1, 1, 1};
    int d                   = 0;
    for (const std::int64_t extent : ne) { extents[d++] = extent; }
    if (t.dtype != dtype || t.ne[0] != extents[0] || t.ne[1] != extents[1] ||
        t.ne[2] != extents[2] || t.ne[3] != extents[3]) {
        reject(op, std::string(name) + " has the wrong dtype or shape");
    }
    if (!t.is_contiguous() || t.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(t.data) % 4) != 0) {
        reject(op, std::string(name) + " must be contiguous, non-null and 4-byte aligned");
    }
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.data);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.data);
    return a_begin < b_begin + b.bytes() && b_begin < a_begin + a.bytes();
}

std::int32_t projection_tokens(const char* op, const Tensor& projection) {
    const std::int64_t tokens = projection.ne[1];
    if (tokens < 1 || tokens > INT32_MAX) { reject(op, "T must be in [1, 2^31)"); }
    return static_cast<std::int32_t>(tokens);
}

} // namespace

void gdp_gating(const Tensor& projection, const Tensor& a_log, const Tensor& dt_bias, Tensor& g,
                Tensor& beta, cudaStream_t stream) {
    constexpr const char* kOp = "gdp_gating";
    const std::int32_t tokens = projection_tokens(kOp, projection);
    require(kOp, projection, DType::BF16, {kGdpControlProjectionRows, tokens}, "projection");
    require(kOp, a_log, DType::FP32, {kGdpControlHeads}, "a_log");
    require(kOp, dt_bias, DType::FP32, {kGdpControlHeads}, "dt_bias");
    require(kOp, g, DType::FP32, {kGdpControlHeads, tokens}, "g");
    require(kOp, beta, DType::FP32, {kGdpControlUpdates, kGdpControlHeads, tokens}, "beta");
    for (const Tensor* output : {&g, &beta}) {
        for (const Tensor* input : {&projection, &a_log, &dt_bias}) {
            if (overlaps(*output, *input)) { reject(kOp, "an output overlaps an input"); }
        }
    }
    if (overlaps(g, beta)) { reject(kOp, "g and beta overlap"); }
    detail::gdp_gating_launch(static_cast<const std::uint16_t*>(projection.data),
                              static_cast<const float*>(a_log.data),
                              static_cast<const float*>(dt_bias.data), static_cast<float*>(g.data),
                              static_cast<float*>(beta.data), tokens, stream);
}

void gdp_gated_norm(const Tensor& o, const Tensor& projection, const Tensor& weight, Tensor& out,
                    cudaStream_t stream) {
    constexpr const char* kOp = "gdp_gated_norm";
    const std::int32_t tokens = projection_tokens(kOp, projection);
    require(kOp, projection, DType::BF16, {kGdpControlProjectionRows, tokens}, "projection");
    // o is accepted as [64,24,T] or as its flat view [1536,T].
    if (o.ne[0] == kGdpControlValueDim) {
        require(kOp, o, DType::BF16, {kGdpControlValueDim, kGdpControlHeads, tokens}, "o");
    } else {
        require(kOp, o, DType::BF16, {kGdpControlGateRows, tokens}, "o");
    }
    require(kOp, weight, DType::BF16, {kGdpControlGateRows}, "weight");
    require(kOp, out, DType::BF16, {kGdpControlGateRows, tokens}, "out");
    for (const Tensor* input : {&o, &projection, &weight}) {
        if (overlaps(out, *input)) { reject(kOp, "out overlaps an input"); }
    }
    detail::gdp_gated_norm_launch(static_cast<const std::uint16_t*>(o.data),
                                  static_cast<const std::uint16_t*>(projection.data),
                                  static_cast<const std::uint16_t*>(weight.data),
                                  static_cast<std::uint16_t*>(out.data), tokens, stream);
}

} // namespace ninfer::ops
