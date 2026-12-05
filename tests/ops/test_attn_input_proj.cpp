#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/a4_activation.h"
#include "core/device.h"
#include "core/decode_graph.h"

#include "ops/direct_bf16_weight.h"
#include "ops/input_projection_test_common.h"
#include "ops/sanitizer_scope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;
using namespace ninfer::test::input_projection;

namespace {

// This criterion belongs to the complete A16 attention-input-projection Op.
constexpr ReductionCriterion kAttnInputProjA16Tolerance{2.9e-3, 4.0e-3, 4.5e-3};
constexpr ReductionCriterion kAttnInputProjA4Tolerance{0.16, 1.0 / 256.0, 0.16};
// Retain the original seven grid points while stabilizing the distribution-level A4 criterion.
constexpr std::int32_t kA4SampleRows = 31;

int verify_output(std::string_view label, const GuardedBf16Tensor& output,
                  const quantized_weight::PackedWeight& weight, std::int32_t weight_row_offset,
                  std::int32_t output_rows, const std::vector<float>& activation,
                  std::int32_t hidden, std::int32_t tokens,
                  const ReductionCriterion& criterion = kAttnInputProjA16Tolerance,
                  std::int32_t sample_count           = 7) {
    int failures = output.verify_guards(label);
    failures += output.verify_fully_written(label);
    const std::vector<double> actual =
        gather_rows(output.values(), output_rows, 0, output_rows, tokens, sample_count);
    const std::vector<double> expected = projection_oracle(
        weight, weight_row_offset, output_rows, activation, hidden, tokens, sample_count);
    failures += compare(label, actual, expected, criterion);
    return failures;
}

std::vector<double> bf16_attention_oracle(const HostWeight& weight,
                                          std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

int verify_direct_output(std::string_view label, const GuardedBf16Tensor& output,
                         std::span<const double> expected) {
    int failures = output.verify_guards(label);
    failures += output.verify_fully_written(label);
    failures +=
        compare(label, output.values(), std::vector<double>(expected.begin(), expected.end()),
                kAttnInputProjA16Tolerance);
    return failures;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int verify_direct_output_sampled(std::string_view label, const GuardedBf16Tensor& output,
                                 const HostWeight& weight, std::int32_t parent_row_offset,
                                 std::int32_t output_rows, const std::vector<float>& activation,
                                 std::int32_t hidden, std::int32_t tokens) {
    int failures = output.verify_guards(label);
    failures += output.verify_fully_written(label);
    const std::vector<std::int32_t> rows          = sampled_rows(output_rows);
    const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
    const std::vector<double> values              = output.values();
    std::vector<double> actual;
    std::vector<double> expected;
    actual.reserve(rows.size() * token_samples.size());
    expected.reserve(actual.capacity());
    for (const std::int32_t local_row : rows) {
        for (const std::int32_t token : token_samples) {
            actual.push_back(values[static_cast<std::size_t>(token) * output_rows + local_row]);
            expected.push_back(dot_fp64(
                weight, parent_row_offset + local_row,
                std::span<const float>(activation.data() + static_cast<std::size_t>(token) * hidden,
                                       hidden)));
        }
    }
    failures += compare(label, actual, expected, kAttnInputProjA16Tolerance);
    return failures;
}

int run_bf16_target_case(DeviceWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 5120;
    constexpr std::int32_t kQRows       = 6144;
    constexpr std::int32_t kKvRows      = 1024;
    constexpr std::int32_t kParentRows  = 14336;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 317U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor query(kQRows, tokens);
    GuardedBf16Tensor gate(kQRows, tokens);
    GuardedBf16Tensor key(kKvRows, tokens);
    GuardedBf16Tensor value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor q = query.tensor();
    Tensor g = gate.tensor();
    Tensor k = key.tensor();
    Tensor v = value.tensor();
    ops::attn_input_proj(x, parent.view(), q, g, k, v, nullptr);
    cuda_synchronize();

    constexpr std::int32_t kKeyBegin   = kQRows;
    constexpr std::int32_t kGateBegin  = kKeyBegin + kKvRows;
    constexpr std::int32_t kValueBegin = kGateBegin + kQRows;
    static_assert(kValueBegin + kKvRows == kParentRows);
    const std::string suffix = " BF16 A16 T=" + std::to_string(tokens);
    int failures             = 0;
    if (tokens == 1) {
        const std::vector<double> expected = bf16_attention_oracle(parent.host, activation);
        failures += verify_direct_output(
            "attn q" + suffix, query,
            std::span<const double>(expected.data(), static_cast<std::size_t>(kQRows)));
        failures +=
            verify_direct_output("attn k" + suffix, key,
                                 std::span<const double>(expected.data() + kKeyBegin,
                                                         static_cast<std::size_t>(kKvRows)));
        failures += verify_direct_output("attn gate" + suffix, gate,
                                         std::span<const double>(expected.data() + kGateBegin,
                                                                 static_cast<std::size_t>(kQRows)));
        failures +=
            verify_direct_output("attn value" + suffix, value,
                                 std::span<const double>(expected.data() + kValueBegin,
                                                         static_cast<std::size_t>(kKvRows)));
    } else {
        failures += verify_direct_output_sampled("attn q" + suffix, query, parent.host, 0, kQRows,
                                                 activation, kHidden, tokens);
        failures += verify_direct_output_sampled("attn k" + suffix, key, parent.host, kKeyBegin,
                                                 kKvRows, activation, kHidden, tokens);
        failures += verify_direct_output_sampled("attn gate" + suffix, gate, parent.host,
                                                 kGateBegin, kQRows, activation, kHidden, tokens);
        failures += verify_direct_output_sampled("attn value" + suffix, value, parent.host,
                                                 kValueBegin, kKvRows, activation, kHidden, tokens);
    }
    failures += verify_preserved("attn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("attn parent" + suffix);
    return failures;
}

int run_bf16_panels(DeviceWeight& parent, std::int32_t panel, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 5120;
    constexpr std::int32_t kQRows       = 6144;
    constexpr std::int32_t kKvRows      = 1024;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 359U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor packed_q(kQRows, tokens), packed_gate(kQRows, tokens);
    GuardedBf16Tensor packed_k(kKvRows, tokens), packed_value(kKvRows, tokens);
    GuardedBf16Tensor panel_q(kQRows, tokens), panel_gate(kQRows, tokens);
    GuardedBf16Tensor panel_k(kKvRows, tokens), panel_value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor pq = packed_q.tensor(), pg = packed_gate.tensor(), pk = packed_k.tensor();
    Tensor pv = packed_value.tensor(), cq = panel_q.tensor(), cg = panel_gate.tensor();
    Tensor ck = panel_k.tensor(), cv = panel_value.tensor();
    DeviceArena workspace(256);
    ops::attn_input_proj(x, parent.view(), pq, pg, pk, pv, ops::LinearPolicy::A16Only, workspace,
                         nullptr);
    for (std::int32_t offset = 0; offset < tokens; offset += panel) {
        Tensor panel_x = x.slice(1, offset, panel);
        Tensor out_q = cq.slice(1, offset, panel), out_g = cg.slice(1, offset, panel);
        Tensor out_k = ck.slice(1, offset, panel), out_v = cv.slice(1, offset, panel);
        ops::attn_input_proj(panel_x, parent.view(), out_q, out_g, out_k, out_v,
                             ops::LinearPolicy::A16Only, workspace, nullptr);
    }
    cuda_synchronize();

    int failures     = 0;
    const auto exact = [&](std::string_view name, const GuardedBf16Tensor& packed,
                           const GuardedBf16Tensor& panels) {
        if (packed.bits() == panels.bits()) { return; }
        std::cerr << "attn " << name << " BF16 A16 W" << panel << " panels T=" << tokens
                  << ": packed output differs from panels\n";
        ++failures;
    };
    exact("q", packed_q, panel_q);
    exact("gate", packed_gate, panel_gate);
    exact("k", packed_k, panel_k);
    exact("value", packed_value, panel_value);
    for (const auto& [name, output] :
         std::initializer_list<std::pair<std::string_view, const GuardedBf16Tensor*>>{
             {"packed q", &packed_q},
             {"packed gate", &packed_gate},
             {"packed k", &packed_k},
             {"packed value", &packed_value},
             {"panel q", &panel_q},
             {"panel gate", &panel_gate},
             {"panel k", &panel_k},
             {"panel value", &panel_value},
         }) {
        failures += output->verify_guards(name);
        failures += output->verify_fully_written(name);
    }
    failures += verify_preserved("attn BF16 panels x", device_activation, activation_bits);
    failures += parent.verify_preserved("attn BF16 panels parent");
    return failures;
}

int run_bf16_target() {
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kParentRows = 14336;
    DeviceWeight parent(make_patterned(kParentRows, kHidden, 313U));
    int failures = 0;
    if (ops::attn_input_proj_workspace_capacity_bytes(QType::BF16_CTRL, kParentRows, kHidden,
                                                      ops::LinearPolicy::A16Only, 1, 1024) != 0) {
        std::cerr << "BF16 attention input workspace interval is not zero-capacity\n";
        ++failures;
    }
    for (const std::int32_t tokens : {1, 2, 5, 10, 15, 20, 25, 30, 32, 36, 37, 128}) {
        failures += run_bf16_target_case(parent, tokens);
    }
    // Packed verify W=2..8 across C=2..6 must reproduce each request's panel exactly.
    for (std::int32_t panel = 2; panel <= 8; ++panel) {
        for (std::int32_t batch = 2; batch <= 8; ++batch) {
            failures += run_bf16_panels(parent, panel, panel * batch);
        }
    }
    return failures;
}

// Runs either NVFP4 parent: [14336,5120] with 1024 key/value rows or [13312,2560] with 512.
int run_nvfp4_target_case(DevicePackedWeight& parent, std::int32_t tokens,
                          ops::LinearPolicy policy = ops::LinearPolicy::A16Only) {
    const std::int32_t hidden      = parent.host.weight.k;
    const std::int32_t parent_rows = parent.host.weight.n;
    constexpr std::int32_t kQRows  = 6144;
    const std::int32_t kv_rows     = hidden == 5120 ? 1024 : 512;
    const std::vector<float> activation =
        make_bf16_activation(hidden, tokens, 337U + static_cast<std::uint32_t>(tokens));
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor query(kQRows, tokens);
    GuardedBf16Tensor gate(kQRows, tokens);
    GuardedBf16Tensor key(kv_rows, tokens);
    GuardedBf16Tensor value(kv_rows, tokens);
    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor q                   = query.tensor();
    Tensor g                   = gate.tensor();
    Tensor k                   = key.tensor();
    Tensor v                   = value.tensor();
    const std::size_t capacity = ops::attn_input_proj_workspace_capacity_bytes(
        QType::NVFP4, parent_rows, hidden, policy, tokens, tokens);
    DeviceArena workspace(std::max<std::size_t>(capacity, 256));
    ops::attn_input_proj(x, parent.view(), q, g, k, v, policy, workspace, nullptr);
    cuda_synchronize();

    const std::int32_t key_begin   = kQRows;
    const std::int32_t gate_begin  = key_begin + kv_rows;
    const std::int32_t value_begin = gate_begin + kQRows;
    int failures                   = 0;
    const bool a4                  = policy == ops::LinearPolicy::AllowA4 && tokens >= 4;
    const bool a8                  = policy == ops::LinearPolicy::AllowA8 && tokens >= 4;
    constexpr ReductionCriterion a8_criterion{0.04, 1.0 / 256.0, 0.06};
    const ReductionCriterion& criterion =
        a8 ? a8_criterion : (a4 ? kAttnInputProjA4Tolerance : kAttnInputProjA16Tolerance);
    const std::int32_t sample_count = a4 ? kA4SampleRows : 7;
    const std::string suffix        = std::string(" NVFP4 K=") + std::to_string(hidden) +
                                      (a8 ? " A8" : (a4 ? " A4" : " A16")) +
                                      " T=" + std::to_string(tokens);
    failures += verify_output("attn q" + suffix, query, parent.host, 0, kQRows, activation, hidden,
                              tokens, criterion, sample_count);
    failures += verify_output("attn k" + suffix, key, parent.host, key_begin, kv_rows, activation,
                              hidden, tokens, criterion, sample_count);
    failures += verify_output("attn gate" + suffix, gate, parent.host, gate_begin, kQRows,
                              activation, hidden, tokens, criterion, sample_count);
    failures += verify_output("attn value" + suffix, value, parent.host, value_begin, kv_rows,
                              activation, hidden, tokens, criterion, sample_count);
    failures += verify_preserved("attn x" + suffix, device_activation, activation_bits);
    failures += parent.verify_preserved("attn parent" + suffix);
    return failures;
}

int run_nvfp4_panels(DevicePackedWeight& parent, std::int32_t tokens, std::int32_t panel,
                     ops::LinearPolicy policy) {
    constexpr std::int32_t kHidden      = 5120;
    constexpr std::int32_t kQRows       = 6144;
    constexpr std::int32_t kKvRows      = 1024;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 373U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor packed_q(kQRows, tokens), packed_gate(kQRows, tokens);
    GuardedBf16Tensor packed_k(kKvRows, tokens), packed_value(kKvRows, tokens);
    GuardedBf16Tensor panel_q(kQRows, tokens), panel_gate(kQRows, tokens);
    GuardedBf16Tensor panel_k(kKvRows, tokens), panel_value(kKvRows, tokens);
    Tensor x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor pq = packed_q.tensor(), pg = packed_gate.tensor(), pk = packed_k.tensor();
    Tensor pv = packed_value.tensor(), cq = panel_q.tensor(), cg = panel_gate.tensor();
    Tensor ck = panel_k.tensor(), cv = panel_value.tensor();
    DeviceArena workspace(
        std::max<std::size_t>(256, ops::attn_input_proj_workspace_capacity_bytes(
                                       QType::NVFP4, 14336, kHidden, policy, 1, tokens)));
    ops::attn_input_proj(x, parent.view(), pq, pg, pk, pv, policy, workspace, nullptr);
    for (std::int32_t offset = 0; offset < tokens; offset += panel) {
        Tensor panel_x = x.slice(1, offset, panel);
        Tensor out_q = cq.slice(1, offset, panel), out_g = cg.slice(1, offset, panel);
        Tensor out_k = ck.slice(1, offset, panel), out_v = cv.slice(1, offset, panel);
        ops::attn_input_proj(panel_x, parent.view(), out_q, out_g, out_k, out_v, policy, workspace,
                             nullptr);
    }
    cuda_synchronize();

    int failures     = 0;
    const auto exact = [&](std::string_view name, const GuardedBf16Tensor& packed,
                           const GuardedBf16Tensor& panels) {
        if (packed.bits() == panels.bits()) { return; }
        std::cerr << "attn " << name << " NVFP4 policy=" << static_cast<int>(policy) << " W"
                  << panel << " panels T=" << tokens << ": packed output differs from panels\n";
        ++failures;
    };
    exact("q", packed_q, panel_q);
    exact("gate", packed_gate, panel_gate);
    exact("k", packed_k, panel_k);
    exact("value", packed_value, panel_value);
    for (const auto& [name, output] :
         std::initializer_list<std::pair<std::string_view, const GuardedBf16Tensor*>>{
             {"packed q", &packed_q},
             {"packed gate", &packed_gate},
             {"packed k", &packed_k},
             {"packed value", &packed_value},
             {"panel q", &panel_q},
             {"panel gate", &panel_gate},
             {"panel k", &panel_k},
             {"panel value", &panel_value},
         }) {
        failures += output->verify_guards(name);
        failures += output->verify_fully_written(name);
    }
    failures += verify_preserved("attn NVFP4 panels x", device_activation, activation_bits);
    failures += parent.verify_preserved("attn NVFP4 panels parent");
    return failures;
}

int run_nvfp4_packed_column0(DevicePackedWeight& parent, std::int32_t tokens) {
    constexpr std::int32_t kHidden      = 5120;
    constexpr std::int32_t kQRows       = 6144;
    constexpr std::int32_t kKvRows      = 1024;
    const std::vector<float> activation = make_bf16_activation(kHidden, tokens, 337U + tokens);
    const std::vector<std::uint16_t> activation_bits = bf16_bits(activation);
    DeviceBuffer device_activation                   = to_device(activation_bits);

    GuardedBf16Tensor packed_q(kQRows, tokens);
    GuardedBf16Tensor packed_gate(kQRows, tokens);
    GuardedBf16Tensor packed_key(kKvRows, tokens);
    GuardedBf16Tensor packed_value(kKvRows, tokens);
    GuardedBf16Tensor decode_q(kQRows, 1);
    GuardedBf16Tensor decode_gate(kQRows, 1);
    GuardedBf16Tensor decode_key(kKvRows, 1);
    GuardedBf16Tensor decode_value(kKvRows, 1);

    Tensor packed_x(device_activation.p, DType::BF16, {kHidden, tokens});
    Tensor decode_x(device_activation.p, DType::BF16, {kHidden, 1});
    Tensor pq = packed_q.tensor();
    Tensor pg = packed_gate.tensor();
    Tensor pk = packed_key.tensor();
    Tensor pv = packed_value.tensor();
    Tensor dq = decode_q.tensor();
    Tensor dg = decode_gate.tensor();
    Tensor dk = decode_key.tensor();
    Tensor dv = decode_value.tensor();

    const std::size_t packed_capacity = ops::attn_input_proj_workspace_capacity_bytes(
        QType::NVFP4, 14336, kHidden, ops::LinearPolicy::AllowA4, tokens, tokens);
    const std::size_t decode_capacity = ops::attn_input_proj_workspace_capacity_bytes(
        QType::NVFP4, 14336, kHidden, ops::LinearPolicy::A16Only, 1, 1);
    DeviceArena packed_workspace(std::max<std::size_t>(packed_capacity, 256));
    DeviceArena decode_workspace(std::max<std::size_t>(decode_capacity, 256));
    ops::attn_input_proj(packed_x, parent.view(), pq, pg, pk, pv, ops::LinearPolicy::AllowA4,
                         packed_workspace, nullptr);
    ops::attn_input_proj(decode_x, parent.view(), dq, dg, dk, dv, ops::LinearPolicy::A16Only,
                         decode_workspace, nullptr);
    cuda_synchronize();

    const std::string suffix = std::string(" NVFP4 A4 packed-col0 T=") + std::to_string(tokens);
    int failures             = 0;
    failures +=
        compare_column0("attn q" + suffix, packed_q, decode_q, kQRows, kAttnInputProjA16Tolerance);
    failures += compare_column0("attn gate" + suffix, packed_gate, decode_gate, kQRows,
                                kAttnInputProjA16Tolerance);
    failures += compare_column0("attn k" + suffix, packed_key, decode_key, kKvRows,
                                kAttnInputProjA16Tolerance);
    failures += compare_column0("attn value" + suffix, packed_value, decode_value, kKvRows,
                                kAttnInputProjA16Tolerance);
    return failures;
}

int run_nvfp4_target() {
    constexpr std::int32_t kHidden     = 5120;
    constexpr std::int32_t kParentRows = 14336;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::NVFP4, kParentRows, kHidden, 331U, options));

    int failures = 0;
    // A16 serves T=1 and the widths below the W4A4 cutover (kA4AttnInputMinTokens).
    for (std::int32_t tokens = 1; tokens < ops::kA4AttnInputMinTokens; ++tokens) {
        failures += run_nvfp4_target_case(parent, tokens);
    }
    // Every verify width uses A8; aggregates across C<=8 equal their W-panels.
    for (const std::int32_t panel : {2, 3, 4, 5, 6, 7, 8}) {
        for (std::int32_t batch = 2; batch <= 8; ++batch) {
            failures += run_nvfp4_panels(parent, panel * batch, panel, ops::LinearPolicy::AllowA8);
        }
    }
    for (const std::int32_t tokens :
         {1, 4, 15, 36, 100, 160, 240, 255, 256, 257, 384, 385, 777, 1024, 1025, 1500}) {
        failures += run_nvfp4_target_case(parent, tokens, ops::LinearPolicy::AllowA4);
    }
    for (const std::int32_t tokens : {4,  5,  6,  8,  10, 12, 15, 16, 18, 20,  24, 25,
                                      30, 33, 36, 42, 48, 49, 56, 63, 64, 112, 128}) {
        failures += run_nvfp4_target_case(parent, tokens, ops::LinearPolicy::AllowA8);
    }
    for (const std::int32_t tokens : {2}) { failures += run_nvfp4_packed_column0(parent, tokens); }
    return failures;
}

// The [13312,2560] parent admits only A16Only: the T=1 GEMV and the BF16-activation MMA at every
// T>=2, whose wide tiles change at each eight-token panel count 1..8 (T=64) and repeat beyond.
// Distinct parent rows make a misrouted query/key/gate/value range visible to the oracle.
int run_nvfp4_2560_target() {
    constexpr std::int32_t kHidden     = 2560;
    constexpr std::int32_t kParentRows = 13312;
    DevicePackedWeight parent(
        with_distinct_nvfp4_rows(make_nvfp4_a16_weight(kParentRows, kHidden, 333U)));
    int failures = 0;
    for (const std::int32_t tokens :
         {1, 2, 3, 8, 9, 16, 17, 24, 25, 32, 33, 36, 40, 41, 48, 49, 56, 57, 64, 65, 300, 1000}) {
        failures += run_nvfp4_target_case(parent, tokens);
    }
    if (ops::attn_input_proj_workspace_capacity_bytes(QType::NVFP4, kParentRows, kHidden,
                                                      ops::LinearPolicy::A16Only, 1, 4096) != 0) {
        std::cerr << "NVFP4 K=2560 attention input A16 workspace interval is not zero-capacity\n";
        ++failures;
    }
    failures += expect_invalid_argument(
        [&] {
            return ops::attn_input_proj_workspace_capacity_bytes(QType::NVFP4, kParentRows, kHidden,
                                                                 ops::LinearPolicy::AllowA8, 1, 1);
        },
        "NVFP4 K=2560 attention input accepted AllowA8");
    return failures;
}

constexpr ReductionCriterion kFp8AttnInputProjA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
constexpr ReductionCriterion kAttnInputProjA8Tolerance{0.04, 1.0 / 256.0, 0.06};

// Runs either FP8 parent: [14336,5120] with 6144 query/gate and 1024 key/value rows, or Qwen4
// [9216,2048] with 4096 and 512.
int run_target_projection_case(DevicePackedWeight& parent, int tokens, ops::LinearPolicy policy,
                               bool replay = false) {
    const int hidden      = parent.host.weight.k;
    const int parent_rows = parent.host.weight.n;
    const int kvrows      = hidden == 5120 ? 1024 : 512;
    const int qrows       = (parent_rows - 2 * kvrows) / 2;
    auto activation       = make_bf16_activation(hidden, tokens, 101U + tokens);
    auto activation_bits  = bf16_bits(activation);
    DeviceBuffer input    = to_device(activation_bits);
    GuardedBf16Tensor query(qrows, tokens), gate(qrows, tokens), key(kvrows, tokens),
        value(kvrows, tokens);
    Tensor x(input.p, DType::BF16, {hidden, tokens}), q = query.tensor(), g = gate.tensor(),
                                                      k = key.tensor(), v = value.tensor();
    const auto capacity = ops::attn_input_proj_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16S, parent_rows, hidden, policy, tokens, tokens);
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
    DeviceArena workspace(DeviceSpan{scratch.data(), std::max<std::size_t>(capacity, 1)});
    DeviceContext device;
    const auto launch = [&] {
        if (policy == ops::LinearPolicy::A16Only && (tokens % 2))
            ops::attn_input_proj(x, parent.view(), q, g, k, v, device.stream);
        else
            ops::attn_input_proj(x, parent.view(), q, g, k, v, policy, workspace, device.stream);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    cuda_synchronize();
    if (replay) {
        definition.capture(device.stream, launch);
        graph.instantiate(definition);
    }
    int failures = 0;
    for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
        if (phase) {
            for (auto& element : activation) element = -element;
            activation_bits = bf16_bits(activation);
            input.copy_from_host(activation_bits.data(), input.bytes);
        }
        scratch.fill(phase ? 0xa5 : 0x5a);
        cuda_synchronize();
        for (Tensor* out : {&q, &g, &k, &v})
            CUDA_CHECK(cudaMemsetAsync(out->data, 0xff, std::size_t(out->ne[0]) * tokens * 2,
                                       device.stream));
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        const bool a8            = policy == ops::LinearPolicy::AllowA8;
        const auto criterion     = a8 ? kAttnInputProjA8Tolerance : kFp8AttnInputProjA16Tolerance;
        const int sample_count   = (a8 || replay) ? 31 : 7;
        const std::string suffix = std::string(" FP8 K=") + std::to_string(hidden) +
                                   (a8 ? " allow-a8" : " a16") + " T=" + std::to_string(tokens) +
                                   " phase=" + std::to_string(phase);
        failures += verify_output("attn q" + suffix, query, parent.host, 0, qrows, activation,
                                  hidden, tokens, criterion, sample_count);
        failures += verify_output("attn k" + suffix, key, parent.host, qrows, kvrows, activation,
                                  hidden, tokens, criterion, sample_count);
        failures += verify_output("attn gate" + suffix, gate, parent.host, qrows + kvrows, qrows,
                                  activation, hidden, tokens, criterion, sample_count);
        failures += verify_output("attn value" + suffix, value, parent.host, 2 * qrows + kvrows,
                                  kvrows, activation, hidden, tokens, criterion, sample_count);
        failures += verify_preserved("attn input" + suffix, input, activation_bits);
        failures += scratch.verify_guards(suffix);
        if (workspace.used() != 0 || workspace.peak_used() > capacity) {
            std::cerr << "attention projection workspace exceeds query or leaks a scope\n";
            ++failures;
        }
    }
    failures += parent.verify_preserved("attn parent");
    return failures;
}

int run_fp8_target() {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kRows   = 14336;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, 349U));

    int failures = 0;
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        std::size_t peak = 0;
        for (int t = 1; t <= 128; ++t) {
            peak = std::max(peak, ops::attn_input_proj_workspace_capacity_bytes(
                                      QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, policy, t, t));
            failures += run_target_projection_case(parent, t, policy);
        }
        const auto interval = ops::attn_input_proj_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, policy, 1, 128);
        if (interval != peak || (policy == ops::LinearPolicy::A16Only && interval != 0)) {
            std::cerr << "FP8 attention projection workspace interval mismatch\n";
            ++failures;
        }
        for (int t : {129, 144, 145, 160, 161, 192, 193, 256, 257, 1024})
            failures += run_target_projection_case(parent, t, policy);
        for (int t : {1,  4,  5,  6,  8,  9,  16,  24,  25,  32,  33,  34,
                      64, 65, 80, 81, 96, 97, 128, 129, 144, 145, 160, 161})
            failures += run_target_projection_case(parent, t, policy, true);
    }
    return failures;
}

// The Qwen4 [9216,2048] parent admits only A16Only: the T=1 GEMV, the SIMT widths T=2..5, every
// small-T MMA tile (8 to 40 columns, through T=33) and each GEMM tile on both sides of its
// boundary, plus graph replays. Distinct parent rows make a misrouted query/key/gate/value range
// visible to the oracle.
int run_fp8_qwen4_target(std::span<const std::int32_t> widths,
                         std::span<const std::int32_t> replay_widths) {
    constexpr std::int32_t kHidden = 2048;
    constexpr std::int32_t kRows   = 9216;
    DevicePackedWeight parent(with_distinct_fp8_rows(quantized_weight::make_patterned_weight(
        QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, 351U)));
    int failures = 0;
    for (const std::int32_t t : widths) {
        failures += run_target_projection_case(parent, t, ops::LinearPolicy::A16Only);
    }
    for (const std::int32_t t : replay_widths) {
        failures += run_target_projection_case(parent, t, ops::LinearPolicy::A16Only, true);
    }
    if (ops::attn_input_proj_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden,
                                                      ops::LinearPolicy::A16Only, 1, 4096) != 0) {
        std::cerr << "FP8 K=2048 attention input A16 workspace interval is not zero-capacity\n";
        ++failures;
    }
    failures += expect_invalid_argument(
        [&] {
            return ops::attn_input_proj_workspace_capacity_bytes(
                QType::FP8_E4M3FN_ROW_BF16S, kRows, kHidden, ops::LinearPolicy::AllowA8, 1, 1);
        },
        "FP8 K=2048 attention input accepted AllowA8");
    return failures;
}

constexpr std::int32_t kFp8Qwen4Widths[]{1,  2,   3,   4,   5,   6,   8,    9,   16, 17,
                                         24, 25,  32,  33,  34,  64,  65,   80,  81, 96,
                                         97, 128, 129, 160, 161, 300, 1000, 4096};
constexpr std::int32_t kFp8Qwen4ReplayWidths[]{1, 5, 9, 33, 65, 129};
// The sanitizer covers the GEMV, a SIMT width, the 8-, 24- and 40-column small-T MMA tiles and each
// GEMM tile (32x64, 32x80, 64x96, 64x128), each with a partial last tile.
constexpr std::int32_t kFp8Qwen4SanitizerWidths[]{1, 4, 7, 17, 33, 63, 79, 95, 193};

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }
    if (ninfer::test::sanitizer_scope(argc, argv)) {
        // The qwen3.8-27b NVFP4 flow binds NVFP4 and BF16 attention-input parents only; the Qwen4
        // FP8 parent adds its own instantiations of every A16 route.
        const int sanitizer_failures = run_bf16_target() + run_nvfp4_target() +
                                       run_fp8_qwen4_target(kFp8Qwen4SanitizerWidths, {});
        std::cout << (sanitizer_failures == 0 ? "OK" : "FAIL")
                  << " attn_input_proj sanitizer cases\n";
        return sanitizer_failures == 0 ? 0 : 1;
    }

    int failures = 0;
    failures += run_fp8_target();
    failures += run_fp8_qwen4_target(kFp8Qwen4Widths, kFp8Qwen4ReplayWidths);
    failures += run_bf16_target();
    failures += run_nvfp4_target();
    failures += run_nvfp4_2560_target();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " attn_input_proj\n";
    return failures == 0 ? 0 : 1;
}
