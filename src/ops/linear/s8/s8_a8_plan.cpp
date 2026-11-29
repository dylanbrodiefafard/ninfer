#include "ops/linear/s8/s8_a8_plan.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/common/math.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

struct Registered {
    S8A8Problem problem;
    std::int32_t small_t_k_split; // warps per row tile along K for decode-band launches
};

// The DeepSeek-V4.1-Flash dense projections. small_t_k_split is the fastest K split of the
// decode-band sweep at T = 1 and T = 6 on the RTX 5090 (plans/deepseek-v4.1-flash.md §5.2).
constexpr Registered kRegistered[] = {
    {{QType::GGML_Q5_K, 32768, 1280, 1}, 5},  // attn_q_b
    {{QType::GGML_Q5_K, 8192, 4096, 8}, 8},   // attn_output_a (grouped)
    {{QType::GGML_Q5_K, 5120, 8192, 1}, 8},   // attn_output_b
    {{QType::GGML_Q5_K, 2304, 5120, 1}, 8},   // shared expert gate, up
    {{QType::GGML_Q5_K, 5120, 2304, 1}, 3},   // shared expert down
    {{QType::GGML_Q5_K, 25600, 6144, 1}, 2},  // engram_kv
    {{QType::GGML_Q5_K, 129280, 5120, 1}, 1}, // output head
    {{QType::W8G32_F16S, 1280, 5120, 1}, 8},  // attn_q_a
    {{QType::W8G32_F16S, 512, 5120, 1}, 10},  // attn_kv
};

// Every registered problem keeps every warp's K range non-empty, fills whole wide CTAs and keeps
// 16-row tiles inside one group.
constexpr bool registry_is_launchable() {
    for (const Registered& r : kRegistered) {
        const std::int32_t group_rows = r.problem.n / r.problem.groups;
        if (r.problem.k % 256 != 0 || r.small_t_k_split < 1 ||
            r.small_t_k_split > kS8A8SmallTMaxKSplit || r.small_t_k_split > r.problem.k / 256 ||
            r.problem.n % (16 * kS8A8WideRowWarps) != 0 || group_rows % 16 != 0) {
            return false;
        }
    }
    return true;
}

static_assert(registry_is_launchable());

const Registered* find_registered(const S8A8Problem& p) {
    for (const Registered& r : kRegistered) {
        if (r.problem.qtype == p.qtype && r.problem.n == p.n && r.problem.k == p.k &&
            r.problem.groups == p.groups) {
            return &r;
        }
    }
    return nullptr;
}

bool aligned16(const void* pointer) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) % 16) == 0;
}

void validate_weight(const S8A8Problem& problem, const Weight& w, const char* op) {
    const auto fail = [op](const char* what) {
        throw std::invalid_argument(std::string(op) + ": " + what);
    };
    if (w.qtype != problem.qtype || w.n != problem.n || w.k != problem.k || w.ndim != 2 ||
        w.shape[0] != problem.n || w.shape[1] != problem.k) {
        fail("weight descriptor does not match the registered [N,K]");
    }
    const auto rows = static_cast<std::uint64_t>(problem.n);
    const auto k    = static_cast<std::uint64_t>(problem.k);
    if (problem.qtype == QType::GGML_Q5_K) {
        constexpr std::uint64_t kBlockBytes = 176;
        if (w.layout != QuantLayout::Contiguous ||
            w.payload_bytes < rows * (k / 256) * kBlockBytes || !aligned16(w.qdata) ||
            w.scales != nullptr || w.qhigh != nullptr) {
            fail("GGML_Q5_K weight must be one Contiguous 16-byte-aligned super-block plane");
        }
        return;
    }
    if (w.layout != QuantLayout::RowSplit || w.scale_dtype != DType::FP16 || w.group != 32 ||
        w.group_size != 32 || w.padded_shape[1] != problem.k || !aligned16(w.qdata) ||
        !aligned16(w.scales) || w.qhigh != nullptr || w.high_plane_bytes != 0) {
        fail("W8G32_F16S weight must be RowSplit with 16-byte-aligned code and FP16 scale planes");
    }
    if (w.payload_bytes < round_up<std::uint64_t>(rows * k, 256) + rows * (k / 32) * 2) {
        fail("W8G32_F16S payload is too small");
    }
}

} // namespace

S8A8Launch select_s8_a8_launch(const S8A8Problem& problem, std::int32_t tokens) {
    const Registered* registered = find_registered(problem);
    if (registered == nullptr || tokens <= 0) {
        throw std::invalid_argument("s8_a8_linear: unregistered problem or T");
    }
    if (tokens <= 8 * kS8A8SmallTMaxTokenTiles) {
        return {div_up(tokens, 8), 1, registered->small_t_k_split};
    }
    // The token tiles form grid.y, which CUDA bounds at 65535.
    constexpr std::int32_t kMaxTokens = 65535 * 8 * kS8A8WideTokenTiles;
    if (tokens > kMaxTokens) { throw std::invalid_argument("s8_a8_linear: T exceeds the grid"); }
    return {kS8A8WideTokenTiles, kS8A8WideRowWarps, 1};
}

void validate_s8_a8_call(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         const Tensor& out, const char* op) {
    if (find_registered(problem) == nullptr) {
        throw std::invalid_argument(std::string(op) + ": unregistered weight problem");
    }
    validate_weight(problem, weight, op);
    const std::int32_t tokens = validate_i8g32_activation(x, problem.groups * problem.k, op);
    if ((out.dtype != DType::FP32 && out.dtype != DType::BF16) || out.ne[0] != problem.n ||
        out.ne[1] != tokens || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous() ||
        !aligned16(out.data)) {
        throw std::invalid_argument(std::string(op) +
                                    ": out must be contiguous 16-byte-aligned FP32 or BF16 [N,T]");
    }
}

} // namespace ninfer::ops::detail
