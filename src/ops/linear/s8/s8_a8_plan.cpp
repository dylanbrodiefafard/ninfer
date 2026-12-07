#include "ops/linear/s8/s8_a8_plan.h"

#include "ops/common/i8g32_activation_check.h"
#include "ops/common/math.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

struct Registered {
    S8A8Problem problem;
    std::int32_t decode_token_tiles; // 8-token tiles of the widest decode-band call
    std::int32_t decode_k_split;     // warps per row tile along K in the decode band
    std::int32_t staged_row_warps;   // row tiles per CTA in the staged route
    std::int32_t staged_k_split;     // warps per row tile along K in the staged route
};

// The DeepSeek-V4.1-Flash dense projections, tuned on the RTX 5090 under CUDA graphs with cold
// weights (plans/deepseek-v4.1-flash.md §5.2). decode_token_tiles is the faster route at
// T = 17..24 in a cold A/B of the two (S19): three tiles for attn_q_a, attn_kv and the shared
// expert's gate and up, whose staged launches have too few CTAs (about 2.1x and 1.1-1.2x faster
// in the band), two for the rest, whose staged route is 1.2-1.8x faster there. decode_k_split is
// the fastest of K splits 2..10 at T = 1, 6 and 16 (1 for the head, whose 8,080 row tiles fill
// the GPU); the third tile reuses it untuned. The staged pair is the faster of (8, 1) and (4, 2)
// at the verify widths T = 24 and 72, which (4, 2) wins wherever K / 256 is even; (8, 1) is
// faster at prefill widths for some of those problems, and is the only choice for an odd
// K / 256 or the large-N problems.
constexpr Registered kRegistered[] = {
    {{QType::GGML_Q5_K, 32768, 1280, 1}, 2, 5, 8, 1},  // attn_q_b
    {kQ5kGroupedOutput, 2, kQ5kGroupedKSplit, 4, 2},   // attn_output_a (grouped)
    {{QType::GGML_Q5_K, 5120, 8192, 1}, 2, 3, 4, 2},   // attn_output_b
    {{QType::GGML_Q5_K, 2304, 5120, 1}, 3, 8, 4, 2},   // shared expert gate, up
    {{QType::GGML_Q5_K, 5120, 2304, 1}, 2, 3, 8, 1},   // shared expert down
    {{QType::GGML_Q5_K, 25600, 6144, 1}, 2, 2, 8, 1},  // engram_kv
    {{QType::GGML_Q5_K, 129280, 5120, 1}, 2, 1, 8, 1}, // output head
    {{QType::W8G32_F16S, 1280, 5120, 1}, 3, 10, 4, 2}, // attn_q_a
    {{QType::W8G32_F16S, 512, 5120, 1}, 3, 10, 4, 2},  // attn_kv
    // The DSpark drafter's requantized projections (plans/deepseek-v4.1-flash.md Section 3.2) at
    // the shapes of the target's Q5_K problems above, with their configurations, plus main_proj
    // (two decode tiles, as its target-shaped neighbour attn_output_b). Not separately tuned: the
    // drafter runs at T = 5 B (B lanes) and T <= 72 (ring maintenance).
    {{QType::W8G32_F16S, 32768, 1280, 1}, 2, 5, 8, 1},  // dspark attn_q_b
    {{QType::W8G32_F16S, 8192, 4096, 8}, 2, 2, 4, 2},   // dspark attn_output_a (grouped)
    {{QType::W8G32_F16S, 5120, 8192, 1}, 2, 3, 4, 2},   // dspark attn_output_b
    {{QType::W8G32_F16S, 2304, 5120, 1}, 3, 8, 4, 2},   // dspark shared expert gate, up
    {{QType::W8G32_F16S, 5120, 2304, 1}, 2, 3, 8, 1},   // dspark shared expert down
    {{QType::W8G32_F16S, 5120, 15360, 1}, 2, 10, 4, 2}, // dspark main_proj
};

[[nodiscard]] constexpr bool is_staged_config(std::int32_t row_warps, std::int32_t k_split) {
    for (const S8A8StagedConfig config : kS8A8StagedConfigs) {
        if (config.row_warps == row_warps && config.k_split == k_split) { return true; }
    }
    return false;
}

// Every registered problem has an instantiated decode-band width, keeps every decode warp's K
// range non-empty, uses an instantiated staged configuration whose K split divides K / 256, fills
// whole staged CTAs and keeps each staged CTA's rows inside one group.
constexpr bool registry_is_launchable() {
    for (const Registered& r : kRegistered) {
        const std::int32_t group_rows = r.problem.n / r.problem.groups;
        const std::int32_t k_blocks   = r.problem.k / 256;
        if (r.problem.k % 256 != 0 || r.decode_token_tiles < kS8A8DecodeMinTokenTiles ||
            r.decode_token_tiles > kS8A8DecodeMaxTokenTiles || r.decode_k_split < 1 ||
            r.decode_k_split > kS8A8DecodeMaxKSplit || r.decode_k_split > k_blocks ||
            !is_staged_config(r.staged_row_warps, r.staged_k_split) ||
            k_blocks % r.staged_k_split != 0 || r.problem.n % (16 * r.staged_row_warps) != 0 ||
            group_rows % (16 * r.staged_row_warps) != 0) {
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
    if (tokens <= 8 * registered->decode_token_tiles) {
        return {S8A8Route::DecodeBand, div_up(tokens, 8), 1, registered->decode_k_split};
    }
    const std::int32_t token_tiles = std::min(div_up(tokens, 8), kS8A8StagedMaxTokenTiles);
    // The token tiles form grid.y, which CUDA bounds at 65535.
    constexpr std::int32_t kMaxTokens = 65535 * 8 * kS8A8StagedMaxTokenTiles;
    if (tokens > kMaxTokens) { throw std::invalid_argument("s8_a8_linear: T exceeds the grid"); }
    return {S8A8Route::Staged, token_tiles, registered->staged_row_warps,
            registered->staged_k_split};
}

std::int32_t validate_s8_a8_inputs(const S8A8Problem& problem, const Weight& weight,
                                   const I8G32Activation& x, const char* op) {
    if (find_registered(problem) == nullptr) {
        throw std::invalid_argument(std::string(op) + ": unregistered weight problem");
    }
    validate_weight(problem, weight, op);
    return validate_i8g32_activation(x, problem.groups * problem.k, op);
}

void validate_s8_a8_call(const S8A8Problem& problem, const Weight& weight, const I8G32Activation& x,
                         const Tensor& out, const char* op) {
    const std::int32_t tokens = validate_s8_a8_inputs(problem, weight, x, op);
    if ((out.dtype != DType::FP32 && out.dtype != DType::BF16) || out.ne[0] != problem.n ||
        out.ne[1] != tokens || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous() ||
        !aligned16(out.data)) {
        throw std::invalid_argument(std::string(op) +
                                    ": out must be contiguous 16-byte-aligned FP32 or BF16 [N,T]");
    }
}

void validate_s8_a8_pair(const S8A8Problem& first, const Weight& first_weight,
                         const Tensor& first_out, const S8A8Problem& second,
                         const Weight& second_weight, const Tensor& second_out,
                         const I8G32Activation& x, const char* op) {
    validate_s8_a8_call(first, first_weight, x, first_out, op);
    validate_s8_a8_call(second, second_weight, x, second_out, op);
    const auto fail = [op](const char* what) {
        throw std::invalid_argument(std::string(op) + ": " + what);
    };
    // The registered pairs: attn_q_a with attn_kv, and the shared expert's gate with up (GGML_Q5_K
    // for the target, W8G32_F16S for DSpark). Each shares its decode-band width (three tiles) and
    // K split (10 and 8) in kRegistered, which the single launch requires.
    const auto is = [](const S8A8Problem& p, QType qtype, std::int32_t n, std::int32_t k) {
        return p.qtype == qtype && p.n == n && p.k == k && p.groups == 1;
    };
    const bool q_a_kv =
        is(first, QType::W8G32_F16S, 1280, 5120) && is(second, QType::W8G32_F16S, 512, 5120);
    const bool gate_up =
        (is(first, QType::GGML_Q5_K, 2304, 5120) && is(second, QType::GGML_Q5_K, 2304, 5120)) ||
        (is(first, QType::W8G32_F16S, 2304, 5120) && is(second, QType::W8G32_F16S, 2304, 5120));
    if (!q_a_kv && !gate_up) { fail("unregistered pair of weight problems"); }
    const Registered& first_registered  = *find_registered(first);
    const Registered& second_registered = *find_registered(second);
    if (first_registered.decode_token_tiles != second_registered.decode_token_tiles ||
        first_registered.decode_k_split != second_registered.decode_k_split) {
        fail("the pair's problems must share their decode-band width and K split");
    }
    if (first_out.dtype != second_out.dtype) { fail("both outputs must have one dtype"); }

    struct Range {
        std::uintptr_t begin;
        std::uintptr_t end;
    };

    const auto range = [](const void* data, std::size_t bytes) {
        const auto begin = reinterpret_cast<std::uintptr_t>(data);
        return Range{begin, begin + bytes};
    };
    const auto overlap     = [](Range a, Range b) { return a.begin < b.end && b.begin < a.end; };
    const Range outputs[2] = {range(first_out.data, first_out.bytes()),
                              range(second_out.data, second_out.bytes())};
    // The activation planes may be column slices: their extent runs from the first group's
    // first column to the last group's last column.
    const auto extent = [](const Tensor& plane) {
        return static_cast<std::size_t>(plane.nb[2]) * static_cast<std::size_t>(plane.ne[2] - 1) +
               static_cast<std::size_t>(plane.nb[1]) * static_cast<std::size_t>(plane.ne[1]);
    };
    const Range inputs[4] = {range(x.codes.data, extent(x.codes)),
                             range(x.group_params.data, extent(x.group_params)),
                             range(first_weight.payload, first_weight.payload_bytes),
                             range(second_weight.payload, second_weight.payload_bytes)};
    if (overlap(outputs[0], outputs[1])) { fail("outputs must not overlap"); }
    for (const Range out : outputs) {
        for (const Range in : inputs) {
            if (overlap(out, in)) { fail("an output overlaps the activation or a weight"); }
        }
    }
}

} // namespace ninfer::ops::detail
