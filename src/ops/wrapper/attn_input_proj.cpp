#include "ninfer/ops/attn_input_proj.h"
#include "ops/common/a4_activation_check.h"
#include "ops/common/a8_activation_check.h"

#include "ops/attn_input_proj/bf16/bf16_attn_input_plan.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_matrix(const Tensor& tensor, std::int32_t rows, std::int32_t cols, const char* label) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != rows || tensor.ne[1] != cols ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void require_bf16_contiguous(const Weight& weight, std::int32_t rows, std::int32_t hidden,
                             const char* label) {
    const std::uint64_t payload_bytes = static_cast<std::uint64_t>(rows) *
                                        static_cast<std::uint64_t>(hidden) * sizeof(std::uint16_t);
    if (weight.qtype != QType::BF16_CTRL || weight.layout != QuantLayout::Contiguous ||
        weight.payload_bytes < payload_bytes || weight.high_plane_bytes != 0 || weight.ndim != 2 ||
        weight.n != rows || weight.k != hidden || weight.shape[0] != rows ||
        weight.shape[1] != hidden || weight.padded_shape[0] != rows ||
        weight.padded_shape[1] != hidden || weight.qhigh != nullptr || weight.scales != nullptr ||
        weight.group_size != 0 || weight.group != 0 || !aligned_to(weight.qdata, 16)) {
        throw std::invalid_argument(std::string("attn_input_proj: invalid ") + label);
    }
}

void validate_policy(LinearPolicy policy) {
    switch (policy) {
    case LinearPolicy::A16Only:
    case LinearPolicy::AllowA8:
    case LinearPolicy::AllowA4:
        return;
    }
    throw std::invalid_argument("attn_input_proj: invalid compute policy");
}

void dispatch_single_parent(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                            Tensor& k, Tensor& v, LinearPolicy policy, WorkspaceArena* workspace,
                            cudaStream_t stream) {
    validate_policy(policy);
    if (weight.qtype == QType::BF16_CTRL) {
        constexpr std::int32_t kHidden = 5120;
        constexpr std::int32_t kQRows  = 6144;
        constexpr std::int32_t kKvRows = 1024;
        constexpr std::int32_t kRows   = 14336;
        const std::int32_t cols        = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        if (policy != LinearPolicy::A16Only) {
            throw std::invalid_argument("BF16 attn_input_proj admits only A16");
        }
        require_matrix(x, kHidden, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kKvRows, cols, "k");
        require_matrix(v, kKvRows, cols, "v");
        require_bf16_contiguous(weight, kRows, kHidden, "query/key/gate/value weight");
        detail::bf16_attn_input_dispatch(x, weight, q, gate, k, v, stream);
        return;
    }

    if (weight.qtype == QType::NVFP4) {
        // Registered parents: [14336,5120] with 1024 key/value rows (A16Only, AllowA4, AllowA8)
        // and [13312,2560] with 512 key/value rows (A16Only); both have 6144 query/gate rows.
        constexpr std::int32_t kQRows = 6144;
        const std::int32_t cols       = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        detail::validate_nvfp4_weight(weight, "nvfp4 attn_input_proj");
        const bool hidden_5120 = weight.n == detail::Nvfp4AttnInputGeometry::kOutputRows &&
                                 weight.k == detail::Nvfp4AttnInputGeometry::kInputRows;
        const bool hidden_2560 = weight.n == detail::Nvfp4FlashNextAttnInputGeometry::kOutputRows &&
                                 weight.k == detail::Nvfp4FlashNextAttnInputGeometry::kInputRows;
        if (!hidden_5120 && !hidden_2560) {
            throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
        }
        const bool policy_registered =
            policy == LinearPolicy::A16Only ||
            (hidden_5120 && (policy == LinearPolicy::AllowA4 || policy == LinearPolicy::AllowA8));
        if (!policy_registered) {
            throw std::invalid_argument("NVFP4 attn_input_proj: policy is not registered for K");
        }
        const std::int32_t kv_rows = hidden_5120 ? 1024 : 512;
        require_matrix(x, weight.k, cols, "x");
        require_matrix(q, kQRows, cols, "q");
        require_matrix(gate, kQRows, cols, "gate");
        require_matrix(k, kv_rows, cols, "k");
        require_matrix(v, kv_rows, cols, "v");
        detail::nvfp4_attn_input_dispatch(x, weight, q, gate, k, v, policy, workspace, stream);
        return;
    }

    if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16S) {
        // Registered parents: [14336,5120] with 6144 query/gate and 1024 key/value rows (A16Only,
        // AllowA8) and Qwen4 [9216,2048] with 4096 and 512 rows (A16Only).
        const std::int32_t cols = x.ne[1];
        if (cols <= 0) { throw std::invalid_argument("attn_input_proj: T must be positive"); }
        detail::validate_fp8_weight(weight, "fp8 attn_input_proj");
        const bool hidden_5120 = weight.n == detail::Fp8AttnInputGeometry::kOutputRows &&
                                 weight.k == detail::Fp8AttnInputGeometry::kInputRows;
        const bool hidden_2048 = weight.n == detail::Fp8Qwen4AttnInputGeometry::kOutputRows &&
                                 weight.k == detail::Fp8Qwen4AttnInputGeometry::kInputRows;
        if (!hidden_5120 && !hidden_2048) {
            throw std::invalid_argument("fp8 attn_input_proj: unsupported weight shape");
        }
        const bool policy_registered =
            policy == LinearPolicy::A16Only || (hidden_5120 && policy == LinearPolicy::AllowA8);
        if (!policy_registered) {
            throw std::invalid_argument("FP8 attn_input_proj: policy is not registered for K");
        }
        const std::int32_t query_rows = hidden_5120 ? 6144 : 4096;
        const std::int32_t kv_rows    = hidden_5120 ? 1024 : 512;
        require_matrix(x, weight.k, cols, "x");
        require_matrix(q, query_rows, cols, "q");
        require_matrix(gate, query_rows, cols, "gate");
        require_matrix(k, kv_rows, cols, "k");
        require_matrix(v, kv_rows, cols, "v");
        detail::fp8_attn_input_dispatch(x, weight, q, gate, k, v, policy, workspace, stream);
        return;
    }

    throw std::invalid_argument("attn_input_proj: unsupported parent qtype");
}

} // namespace

std::size_t attn_input_proj_workspace_capacity_bytes(QType parent_qtype, std::int32_t parent_rows,
                                                     std::int32_t input_rows, LinearPolicy policy,
                                                     std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("attn_input_proj workspace: invalid token interval");
    }

    switch (parent_qtype) {
    case QType::BF16_CTRL:
        if (parent_rows != 14336 || input_rows != 5120 || policy != LinearPolicy::A16Only) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported BF16 profile");
        }
        return 0;
    case QType::NVFP4: {
        const bool registered =
            (parent_rows == detail::Nvfp4AttnInputGeometry::kOutputRows &&
             input_rows == detail::Nvfp4AttnInputGeometry::kInputRows &&
             (policy == LinearPolicy::A16Only || policy == LinearPolicy::AllowA4 ||
              policy == LinearPolicy::AllowA8)) ||
            (parent_rows == detail::Nvfp4FlashNextAttnInputGeometry::kOutputRows &&
             input_rows == detail::Nvfp4FlashNextAttnInputGeometry::kInputRows &&
             policy == LinearPolicy::A16Only);
        if (!registered) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported NVFP4 profile");
        }
        return detail::nvfp4_attn_input_workspace_capacity_bytes(input_rows, policy, min_tokens,
                                                                 max_tokens);
    }
    case QType::FP8_E4M3FN_ROW_BF16S: {
        const bool registered =
            (parent_rows == detail::Fp8AttnInputGeometry::kOutputRows &&
             input_rows == detail::Fp8AttnInputGeometry::kInputRows &&
             (policy == LinearPolicy::A16Only || policy == LinearPolicy::AllowA8)) ||
            (parent_rows == detail::Fp8Qwen4AttnInputGeometry::kOutputRows &&
             input_rows == detail::Fp8Qwen4AttnInputGeometry::kInputRows &&
             policy == LinearPolicy::A16Only);
        if (!registered) {
            throw std::invalid_argument("attn_input_proj workspace: unsupported FP8 profile");
        }
        return detail::fp8_attn_input_workspace_capacity_bytes(input_rows, policy, min_tokens,
                                                               max_tokens);
    }
    case QType::W8G32_F16S:
    case QType::Q4G64_F16S:
    case QType::Q5G64_F16S:
    case QType::Q6G64_F16S:
    case QType::FP8_E4M3FN_G32_UE8M0:
    case QType::FP32_CTRL:
    case QType::I32_CTRL:
        break;
    }
    throw std::invalid_argument("attn_input_proj workspace: unsupported parent qtype");
}

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, LinearPolicy policy,
                     WorkspaceArena& workspace, cudaStream_t stream) {
    dispatch_single_parent(x, query_key_gate_value_weight, q, gate, k, v, policy, &workspace,
                           stream);
}

void attn_input_proj(const Tensor& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream) {
    dispatch_single_parent(x, query_key_gate_value_weight, q, gate, k, v, LinearPolicy::A16Only,
                           nullptr, stream);
}

void attn_input_proj(const A8Activation& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream) {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kQRows  = 6144;
    constexpr std::int32_t kKvRows = 1024;
    constexpr std::int32_t kRows   = 14336;
    const std::int64_t columns     = detail::validate_a8_activation(x, kHidden, "attn_input_proj");
    const std::int32_t cols        = x.codes.ne[1];
    if (columns != cols || cols < detail::kNvfp4FirstA8) {
        throw std::invalid_argument("attn_input_proj: A8 activation must be [5120,T] with T >= 2");
    }
    const Weight& weight = query_key_gate_value_weight;
    if (weight.qtype != QType::NVFP4) {
        throw std::invalid_argument("attn_input_proj: an A8 activation requires an NVFP4 weight");
    }
    detail::validate_nvfp4_weight(weight, "nvfp4 attn_input_proj");
    if (weight.n != kRows || weight.k != kHidden) {
        throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
    }
    require_matrix(q, kQRows, cols, "q");
    require_matrix(gate, kQRows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    detail::nvfp4_attn_input_w4a8_project(
        weight, cols,
        {static_cast<std::uint8_t*>(x.codes.data), static_cast<float*>(x.scales.data)}, q, gate, k,
        v, stream);
}

void attn_input_proj(const A4Activation& x, const Weight& query_key_gate_value_weight, Tensor& q,
                     Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream) {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kQRows  = 6144;
    constexpr std::int32_t kKvRows = 1024;
    constexpr std::int32_t kRows   = 14336;
    const std::int32_t cols        = detail::validate_a4_activation(x, kHidden, "attn_input_proj");
    if (cols < kA4AttnInputMinTokens) {
        throw std::invalid_argument("attn_input_proj: A4 activation must be [5120,T] with T >= 4");
    }
    const Weight& weight = query_key_gate_value_weight;
    if (weight.qtype != QType::NVFP4) {
        throw std::invalid_argument("attn_input_proj: an A4 activation requires an NVFP4 weight");
    }
    detail::validate_nvfp4_weight(weight, "nvfp4 attn_input_proj");
    if (weight.n != kRows || weight.k != kHidden) {
        throw std::invalid_argument("nvfp4 attn_input_proj: unsupported weight shape");
    }
    if (x.input_scale_divisor != weight.input_scale_divisor) {
        throw std::invalid_argument(
            "attn_input_proj: A4 activation input scale divisor differs from the weight's");
    }
    require_matrix(q, kQRows, cols, "q");
    require_matrix(gate, kQRows, cols, "gate");
    require_matrix(k, kKvRows, cols, "k");
    require_matrix(v, kKvRows, cols, "v");
    detail::nvfp4_attn_input_w4a4_project(
        weight, cols,
        {static_cast<std::uint8_t*>(x.codes.data), static_cast<std::uint8_t*>(x.scales.data)}, q,
        gate, k, v, stream);
}

} // namespace ninfer::ops
