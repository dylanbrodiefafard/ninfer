#include "ninfer/ops/dflash2_path_select.h"

#include "ops/direct_bf16_weight.h"
#include "ops/input_projection_test_common.h"
#include "ops/launcher/dflash2_path_select.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

namespace {

// Width of the 27B cases; run_nvfp4_projection_q_oracle also covers the 2560 Flash-Next and 2048
// Qwen4 widths.
constexpr std::int32_t kHidden = 5120;
constexpr std::int32_t kRank   = ops::kDflash2PathSelectRank;
constexpr std::int32_t kTopK   = ops::kDflash2PathSelectTopK;

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

bool logit_better(float value, int index, float best_value, int best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

void insert_topk(std::vector<float>& vals, std::vector<int>& idxs, float value, int index) {
    if (index < 0 || !std::isfinite(value) ||
        !logit_better(value, index, vals.back(), idxs.back())) {
        return;
    }
    int pos = kTopK - 1;
    while (pos > 0 && logit_better(value, index, vals[pos - 1], idxs[pos - 1])) {
        vals[pos] = vals[pos - 1];
        idxs[pos] = idxs[pos - 1];
        --pos;
    }
    vals[pos] = value;
    idxs[pos] = index;
}

std::vector<std::int32_t> path_oracle(const std::vector<float>& logits,
                                      const std::vector<float>& hidden, const HostWeight& weight,
                                      const std::vector<float>& pred,
                                      const std::vector<float>& succ,
                                      const std::vector<std::int32_t>& anchors, std::int32_t vocab,
                                      std::int32_t tokens, std::int32_t batch,
                                      std::int32_t codebook_rows) {
    std::vector<std::int32_t> path(static_cast<std::size_t>(tokens) * batch);
    for (std::int32_t b = 0; b < batch; ++b) {
        int prev = anchors[static_cast<std::size_t>(b)];
        for (std::int32_t t = 0; t < tokens; ++t) {
            std::vector<float> top_val(static_cast<std::size_t>(kTopK),
                                       -std::numeric_limits<float>::infinity());
            std::vector<int> top_idx(static_cast<std::size_t>(kTopK), 0x7fffffff);
            const std::size_t logit_col =
                (static_cast<std::size_t>(b) * tokens + t) * static_cast<std::size_t>(vocab);
            for (std::int32_t v = 0; v < vocab; ++v) {
                insert_topk(top_val, top_idx, logits[logit_col + v], v);
            }

            std::vector<float> column(static_cast<std::size_t>(kHidden));
            const std::size_t hid_col =
                (static_cast<std::size_t>(b) * tokens + t) * static_cast<std::size_t>(kHidden);
            for (std::int32_t d = 0; d < kHidden; ++d) {
                column[static_cast<std::size_t>(d)] = hidden[hid_col + d];
            }
            std::vector<double> h(static_cast<std::size_t>(kRank));
            for (std::int32_t r = 0; r < kRank; ++r) {
                h[static_cast<std::size_t>(r)] = dot_fp64(weight, r, column);
            }

            int best_id    = top_idx[0];
            double best_sc = 0.0;
            for (std::int32_t c = 0; c < kTopK; ++c) {
                const int cand = top_idx[static_cast<std::size_t>(c)];
                double acc     = static_cast<double>(top_val[static_cast<std::size_t>(c)]);
                const std::size_t pred_row = static_cast<std::size_t>(prev) * kRank;
                const std::size_t succ_row = static_cast<std::size_t>(cand) * kRank;
                for (std::int32_t r = 0; r < kRank; ++r) {
                    acc +=
                        (static_cast<double>(pred[pred_row + r]) * h[static_cast<std::size_t>(r)]) *
                        static_cast<double>(succ[succ_row + r]);
                }
                if (c == 0 || acc > best_sc || (acc == best_sc && cand < best_id)) {
                    best_sc = acc;
                    best_id = cand;
                }
            }
            path[static_cast<std::size_t>(t) + static_cast<std::size_t>(b) * tokens] = best_id;
            prev                                                                     = best_id;
            (void)codebook_rows;
        }
    }
    return path;
}

void call_path_select(const Tensor& logits, const Tensor& hidden, const Weight& weight,
                      const Tensor& pred, const Tensor& succ, const Tensor& anchors,
                      std::int32_t batch, float temperature, unsigned long long seed, Tensor& path,
                      WorkspaceArena& workspace, cudaStream_t stream,
                      const Tensor* logit_token_ids = nullptr, const Weight* pred_nvfp4 = nullptr,
                      const Weight* succ_nvfp4 = nullptr, Tensor* selector_ids = nullptr,
                      Tensor* selector_q = nullptr, bool force_greedy = false,
                      std::int32_t p_less = 0) {
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) {
        configs[static_cast<std::size_t>(b)].temperature = temperature;
        configs[static_cast<std::size_t>(b)].seed        = seed;
        configs[static_cast<std::size_t>(b)].p_less      = p_less;
    }
    GuardedDeviceBuffer device_configs(configs.size() * sizeof(ops::SamplingConfig));
    device_configs.copy_from_host(configs.data(), device_configs.bytes());
    std::vector<std::int32_t> logical_positions(static_cast<std::size_t>(batch), 100);
    GuardedDeviceBuffer device_positions(logical_positions.size() * sizeof(std::int32_t));
    device_positions.copy_from_host(logical_positions.data(), device_positions.bytes());
    Tensor positions(device_positions.data(), DType::I32, {batch});
    ops::dflash2_path_select(logits, hidden, weight, pred, succ, anchors, positions,
                             reinterpret_cast<const ops::SamplingConfig*>(device_configs.data()),
                             path, workspace, stream, logit_token_ids, pred_nvfp4, succ_nvfp4,
                             selector_ids, selector_q, 0, 0, force_greedy);
    cuda_synchronize();
}

int run_greedy_case(const char* label, std::int32_t vocab, std::int32_t tokens, std::int32_t batch,
                    std::uint32_t seed, bool force_greedy = true, float temperature = 0.6f,
                    std::int32_t p_less = 0) {
    const std::int32_t codebook_rows = vocab;
    HostWeight host_weight           = make_patterned(kRank, kHidden, seed);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens * batch);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens * batch);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * codebook_rows);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * codebook_rows);
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    fill_uniform(logits, seed + 3, -8.0f, 8.0f);
    fill_uniform(hidden, seed + 5, -1.0f, 1.0f);
    fill_uniform(pred, seed + 7, -0.5f, 0.5f);
    fill_uniform(succ, seed + 9, -0.5f, 0.5f);
    round_to_bf16(logits);
    round_to_bf16(hidden);
    round_to_bf16(pred);
    round_to_bf16(succ);
    for (std::int32_t b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)] = (17 + b * 13) % vocab;
    }

    const auto expected = path_oracle(logits, hidden, device_weight.host, pred, succ, anchors,
                                      vocab, tokens, batch, codebook_rows);

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(anchors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * batch *
                                    sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_ids(static_cast<std::size_t>(kTopK) * tokens * batch *
                                       sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_q(static_cast<std::size_t>(kTopK) * tokens * batch *
                                     sizeof(float));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_path.fill(0xcd);
    device_sel_ids.fill(0xcd);
    device_sel_q.fill(0xcd);

    Tensor logits_t = batch == 1
                          ? Tensor(device_logits.data(), DType::BF16, {vocab, tokens})
                          : Tensor(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t = batch == 1
                          ? Tensor(device_hidden.data(), DType::BF16, {kHidden, tokens})
                          : Tensor(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, codebook_rows});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, codebook_rows});
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor path_t    = batch == 1 ? Tensor(device_path.data(), DType::I32, {tokens})
                                  : Tensor(device_path.data(), DType::I32, {tokens, batch});
    Tensor sel_ids_t = batch == 1
                           ? Tensor(device_sel_ids.data(), DType::I32, {kTopK, tokens})
                           : Tensor(device_sel_ids.data(), DType::I32, {kTopK, tokens, batch});
    Tensor sel_q_t = batch == 1 ? Tensor(device_sel_q.data(), DType::FP32, {kTopK, tokens})
                                : Tensor(device_sel_q.data(), DType::FP32, {kTopK, tokens, batch});

    const std::size_t workspace_bytes = ops::dflash2_path_select_workspace_capacity_bytes(
        QType::BF16_CTRL, kHidden, tokens, tokens, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, batch,
                     temperature, 0ull, path_t, workspace, nullptr, nullptr, nullptr, nullptr,
                     &sel_ids_t, &sel_q_t, force_greedy, p_less);
    cuda_synchronize();

    int failures = verify_exact(
        label,
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens) * batch),
        expected);
    const auto got_ids = from_device<std::int32_t>(
        device_sel_ids.data(), static_cast<std::size_t>(kTopK) * tokens * batch);
    const auto got_q =
        from_device<float>(device_sel_q.data(), static_cast<std::size_t>(kTopK) * tokens * batch);
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t hop =
                (static_cast<std::size_t>(b) * tokens + t) * static_cast<std::size_t>(kTopK);
            const int chosen =
                expected[static_cast<std::size_t>(t) + static_cast<std::size_t>(b) * tokens];
            float qsum   = 0.0f;
            int hot      = 0;
            bool matched = false;
            for (std::int32_t c = 0; c < kTopK; ++c) {
                const float qv = got_q[hop + static_cast<std::size_t>(c)];
                qsum += qv;
                if (qv == 1.0f) {
                    ++hot;
                    if (got_ids[hop + static_cast<std::size_t>(c)] == chosen) { matched = true; }
                } else if (qv != 0.0f) {
                    std::cerr << label << ": greedy selector_q not one-hot at t=" << t << "\n";
                    ++failures;
                }
            }
            if (hot != 1 || !matched || qsum != 1.0f) {
                std::cerr << label << ": greedy selector did not one-hot the path token t=" << t
                          << "\n";
                ++failures;
            }
        }
    }
    failures += device_path.verify_guards("dflash2_path_select path");
    failures += device_sel_ids.verify_guards("dflash2_path_select selector_ids");
    failures += device_sel_q.verify_guards("dflash2_path_select selector_q");
    failures += device_weight.verify_preserved("dflash2_path_select weight");
    return failures;
}

int run_stochastic_support_case() {
    constexpr std::int32_t vocab  = 32;
    constexpr std::int32_t tokens = 2;
    HostWeight host_weight        = make_patterned(kRank, kHidden, 9u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < kTopK; ++c) {
            logits[static_cast<std::size_t>(t) * vocab + c] = 8.0f - 0.05f * static_cast<float>(c);
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    const std::int32_t anchor = 3;
    std::vector<std::int32_t> anchors{anchor};

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_path.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor path_t(device_path.data(), DType::I32, {tokens});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, 1, 0.6f,
                     42ull, path_t, workspace, nullptr);
    cuda_synchronize();

    const auto got =
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        if (got[static_cast<std::size_t>(t)] < 0 || got[static_cast<std::size_t>(t)] >= kTopK) {
            std::cerr << "dflash2_path_select stochastic: token outside peaked top-16\n";
            return 1;
        }
    }
    return 0;
}

int run_stochastic_batch_row_invariance_case() {
    constexpr std::int32_t vocab  = 32;
    constexpr std::int32_t tokens = 2;
    constexpr std::int32_t batch  = 2;
    HostWeight host_weight        = make_patterned(kRank, kHidden, 13u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens * batch, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens * batch, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t base = static_cast<std::size_t>(b * tokens + t) * vocab;
            for (std::int32_t c = 0; c < kTopK; ++c) {
                logits[base + static_cast<std::size_t>(c)] = 8.0f - 0.05f * static_cast<float>(c);
            }
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * batch *
                                    sizeof(std::int32_t));
    const std::array<std::int32_t, batch> anchors{3, 3};
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_path.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor path_t(device_path.data(), DType::I32, {tokens, batch});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, batch)));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, batch,
                     0.6f, 42ull, path_t, workspace, nullptr);

    const auto got =
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens) * batch);
    if (!std::equal(got.begin(), got.begin() + tokens, got.begin() + tokens)) {
        std::cerr << "dflash2_path_select stochastic result depends on compact batch row\n";
        return 1;
    }
    return 0;
}

int run_stochastic_selector_q_case() {
    constexpr std::int32_t vocab  = 32;
    constexpr std::int32_t tokens = 2;
    HostWeight host_weight        = make_patterned(kRank, kHidden, 9u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < kTopK; ++c) {
            logits[static_cast<std::size_t>(t) * vocab + c] = 8.0f - 0.05f * static_cast<float>(c);
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    const std::int32_t anchor = 3;

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_ids(static_cast<std::size_t>(kTopK) * tokens *
                                       sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_q(static_cast<std::size_t>(kTopK) * tokens * sizeof(float));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_path.fill(0xcd);
    device_sel_ids.fill(0xcd);
    device_sel_q.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor path_t(device_path.data(), DType::I32, {tokens});
    Tensor sel_ids_t(device_sel_ids.data(), DType::I32, {kTopK, tokens});
    Tensor sel_q_t(device_sel_q.data(), DType::FP32, {kTopK, tokens});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, 1, 0.6f,
                     42ull, path_t, workspace, nullptr, nullptr, nullptr, nullptr, &sel_ids_t,
                     &sel_q_t);
    cuda_synchronize();

    const auto path =
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens));
    const auto ids =
        from_device<std::int32_t>(device_sel_ids.data(), static_cast<std::size_t>(kTopK) * tokens);
    const auto q =
        from_device<float>(device_sel_q.data(), static_cast<std::size_t>(kTopK) * tokens);
    int failures = 0;
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t hop = static_cast<std::size_t>(t) * kTopK;
        float qsum            = 0.0f;
        int hot               = 0;
        int mass_n            = 0;
        bool path_in_list     = false;
        float path_q          = 0.0f;
        for (std::int32_t c = 0; c < kTopK; ++c) {
            const float qv = q[hop + static_cast<std::size_t>(c)];
            qsum += qv;
            if (qv == 1.0f) { ++hot; }
            if (qv > 1.0e-6f) { ++mass_n; }
            if (ids[hop + static_cast<std::size_t>(c)] == path[static_cast<std::size_t>(t)]) {
                path_in_list = true;
                path_q       = qv;
            }
        }
        if (std::abs(qsum - 1.0f) > 1.0e-5f || hot == 1 || mass_n < 2 || !path_in_list ||
            path_q <= 0.0f) {
            std::cerr << "dflash2_path_select stochastic q: hop " << t << " qsum=" << qsum
                      << " hot=" << hot << " mass_n=" << mass_n << " path_q=" << path_q << "\n";
            ++failures;
        }
    }
    failures += device_sel_q.verify_guards("dflash2_path_select stochastic selector_q");
    return failures;
}

int run_shortlist_remap_case() {
    constexpr std::int32_t vocab         = 32;
    constexpr std::int32_t tokens        = 2;
    constexpr std::int32_t codebook_rows = ops::kDflash2PathSelectCodebookRows;
    HostWeight host_weight               = make_patterned(kRank, kHidden, 21u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        logits[static_cast<std::size_t>(t) * vocab + (t + 1)] = 8.0f;
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    std::vector<std::int32_t> token_ids(static_cast<std::size_t>(vocab));
    for (std::int32_t v = 0; v < vocab; ++v) { token_ids[static_cast<std::size_t>(v)] = 1000 + v; }
    const std::int32_t anchor = 1000;
    std::vector<std::int32_t> anchors{anchor};

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(static_cast<std::size_t>(kRank) * codebook_rows *
                                    sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(static_cast<std::size_t>(kRank) * codebook_rows *
                                    sizeof(std::uint16_t));
    GuardedDeviceBuffer device_ids(token_ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.fill(0);
    device_succ.fill(0);
    device_ids.copy_from_host(token_ids.data(), device_ids.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_path.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, codebook_rows});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, codebook_rows});
    Tensor ids_t(device_ids.data(), DType::I32, {vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor path_t(device_path.data(), DType::I32, {tokens});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, 1, 0.0f,
                     0ull, path_t, workspace, nullptr, &ids_t);
    cuda_synchronize();

    const auto got =
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens));
    if (got[0] != 1001 || got[1] != 1002) {
        std::cerr << "dflash2_path_select shortlist remap: expected 1001,1002 got " << got[0] << ","
                  << got[1] << "\n";
        return 1;
    }
    return 0;
}

int run_nan_logits_shortlist_case() {
    constexpr std::int32_t vocab         = 32;
    constexpr std::int32_t tokens        = 4;
    constexpr std::int32_t codebook_rows = ops::kDflash2PathSelectCodebookRows;
    HostWeight host_weight               = make_patterned(kRank, kHidden, 27u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens,
                              std::numeric_limits<float>::quiet_NaN());
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    round_to_bf16(logits);
    round_to_bf16(hidden);
    std::vector<std::int32_t> token_ids(static_cast<std::size_t>(vocab));
    for (std::int32_t v = 0; v < vocab; ++v) { token_ids[static_cast<std::size_t>(v)] = 1000 + v; }
    const std::int32_t anchor = 1000;
    std::vector<std::int32_t> anchors{anchor};

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(static_cast<std::size_t>(kRank) * codebook_rows *
                                    sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(static_cast<std::size_t>(kRank) * codebook_rows *
                                    sizeof(std::uint16_t));
    GuardedDeviceBuffer device_ids(token_ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.fill(0);
    device_succ.fill(0);
    device_ids.copy_from_host(token_ids.data(), device_ids.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_path.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, codebook_rows});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, codebook_rows});
    Tensor ids_t(device_ids.data(), DType::I32, {vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor path_t(device_path.data(), DType::I32, {tokens});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, 1, 0.0f,
                     0ull, path_t, workspace, nullptr, &ids_t);
    cuda_synchronize();

    const auto got =
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens));
    for (std::int32_t t = 0; t < tokens; ++t) {
        if (got[static_cast<std::size_t>(t)] < 1000 ||
            got[static_cast<std::size_t>(t)] >= 1000 + vocab) {
            std::cerr << "dflash2_path_select NaN logits: path token out of shortlist map\n";
            return 1;
        }
    }
    return device_path.verify_guards("dflash2_path_select NaN logits shortlist");
}

int run_tree_layout_case(std::int32_t width) {
    constexpr std::int32_t vocab  = 32;
    constexpr std::int32_t tokens = 2;
    constexpr std::int32_t e      = 40;
    HostWeight host_weight        = make_patterned(kRank, kHidden, 21u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < kTopK; ++c) {
            logits[static_cast<std::size_t>(t) * vocab + c] = 8.0f - 0.1f * static_cast<float>(c);
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    const std::int32_t anchor = 3;
    std::vector<std::int32_t> anchors{anchor};
    std::vector<std::int32_t> frontiers{e};

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_frontiers(sizeof(std::int32_t));
    GuardedDeviceBuffer device_ids(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_parent(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_cache(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_rope(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_mask(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_valid(sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_frontiers.copy_from_host(&e, sizeof(e));

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor frontiers_t(device_frontiers.data(), DType::I32, {1});
    Tensor ids_t(device_ids.data(), DType::I32, {width, 1});
    Tensor parent_t(device_parent.data(), DType::I32, {width, 1});
    Tensor cache_t(device_cache.data(), DType::I32, {width, 1});
    Tensor rope_t(device_rope.data(), DType::I32, {width, 1});
    Tensor mask_t(device_mask.data(), DType::I32, {width, 1});
    Tensor valid_t(device_valid.data(), DType::I32, {1});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    ops::dflash2_tree_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t,
                             frontiers_t, ids_t, parent_t, cache_t, rope_t, mask_t, valid_t,
                             workspace, nullptr);
    cuda_synchronize();

    const auto ids          = from_device<std::int32_t>(device_ids.data(), width);
    const auto parent       = from_device<std::int32_t>(device_parent.data(), width);
    const auto cache        = from_device<std::int32_t>(device_cache.data(), width);
    const auto rope         = from_device<std::int32_t>(device_rope.data(), width);
    const auto mask         = from_device<std::int32_t>(device_mask.data(), width);
    const auto valid        = from_device<std::int32_t>(device_valid.data(), 1);
    int failures            = 0;
    const int live          = valid[0];
    const int expected_live = std::min(width, 1 + ops::kDflash2PathSelectTopK * tokens);
    if (live != expected_live) {
        std::cerr << "dflash2_tree_select: expected live " << expected_live << " got " << live
                  << "\n";
        ++failures;
    }
    if (ids[0] != anchor || parent[0] != -1 || cache[0] != e || rope[0] != e || mask[0] != 1) {
        std::cerr << "dflash2_tree_select: invalid packed root\n";
        ++failures;
    }
    for (int j = 0; j < live; ++j) {
        if (cache[static_cast<std::size_t>(j)] != e + j) {
            std::cerr << "dflash2_tree_select: cache slot " << j << "\n";
            ++failures;
        }
        if (j > 0 &&
            (parent[static_cast<std::size_t>(j)] < 0 || parent[static_cast<std::size_t>(j)] >= j)) {
            std::cerr << "dflash2_tree_select: parent of " << j << " is not prefix-closed\n";
            ++failures;
        }
        if ((mask[static_cast<std::size_t>(j)] & (1 << j)) == 0) {
            std::cerr << "dflash2_tree_select: ancestor mask missing self bit " << j << "\n";
            ++failures;
        }
        if (j > 0) {
            const int p = parent[static_cast<std::size_t>(j)];
            if ((mask[static_cast<std::size_t>(j)] & mask[static_cast<std::size_t>(p)]) !=
                mask[static_cast<std::size_t>(p)]) {
                std::cerr << "dflash2_tree_select: ancestor mask not closed at " << j << "\n";
                ++failures;
            }
        }
    }
    failures += device_ids.verify_guards("dflash2_tree_select ids");
    return failures;
}

int run_tree_compact_case() {
    constexpr std::int32_t vocab  = 32;
    constexpr std::int32_t tokens = 6;
    constexpr std::int32_t width  = ops::kDflash2VerifyWidth;
    constexpr std::int32_t e      = 8;
    HostWeight host_weight        = make_patterned(kRank, kHidden, 23u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t c = 0; c < kTopK; ++c) {
            logits[static_cast<std::size_t>(t) * vocab + c] = 8.0f - 0.1f * static_cast<float>(c);
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    const std::int32_t anchor = 1;
    GuardedDeviceBuffer device_logits(static_cast<std::size_t>(vocab) * tokens *
                                      sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(static_cast<std::size_t>(kHidden) * tokens *
                                      sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(static_cast<std::size_t>(kRank) * vocab *
                                    sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(static_cast<std::size_t>(kRank) * vocab *
                                    sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_frontiers(sizeof(std::int32_t));
    GuardedDeviceBuffer device_ids(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_parent(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_cache(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_rope(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_mask(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_valid(sizeof(std::int32_t));
    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_frontiers.copy_from_host(&e, sizeof(e));

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor frontiers_t(device_frontiers.data(), DType::I32, {1});
    Tensor ids_t(device_ids.data(), DType::I32, {width, 1});
    Tensor parent_t(device_parent.data(), DType::I32, {width, 1});
    Tensor cache_t(device_cache.data(), DType::I32, {width, 1});
    Tensor rope_t(device_rope.data(), DType::I32, {width, 1});
    Tensor mask_t(device_mask.data(), DType::I32, {width, 1});
    Tensor valid_t(device_valid.data(), DType::I32, {1});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    ops::dflash2_tree_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t,
                             frontiers_t, ids_t, parent_t, cache_t, rope_t, mask_t, valid_t,
                             workspace, nullptr);
    cuda_synchronize();

    const auto parent = from_device<std::int32_t>(device_parent.data(), width);
    const auto cache  = from_device<std::int32_t>(device_cache.data(), width);
    const auto valid  = from_device<std::int32_t>(device_valid.data(), 1);
    const int live    = valid[0];
    int failures      = 0;
    if (live != width) {
        std::cerr << "dflash2_tree_select compact: expected live " << width << " got " << live
                  << "\n";
        ++failures;
    }
    // Depth-first preorder: every column's parent lies on the root path of the previous column.
    for (int j = 2; j < live; ++j) {
        bool on_path = false;
        for (int cur = j - 1; cur >= 0; cur = parent[static_cast<std::size_t>(cur)]) {
            if (cur == parent[static_cast<std::size_t>(j)]) { on_path = true; }
        }
        if (!on_path) {
            std::cerr << "dflash2_tree_select compact: column " << j << " breaks preorder\n";
            ++failures;
        }
    }
    for (int j = 1; j < live; ++j) {
        if (parent[static_cast<std::size_t>(j)] < 0 || parent[static_cast<std::size_t>(j)] >= j ||
            cache[static_cast<std::size_t>(j)] != e + j) {
            std::cerr << "dflash2_tree_select compact: invalid packed column " << j << "\n";
            ++failures;
        }
    }
    return failures;
}

int run_nvfp4_codebook_greedy_case(const char* label, std::int32_t tokens, std::int32_t batch,
                                   std::uint32_t seed) {
    constexpr std::int32_t vocab         = 128;
    constexpr std::int32_t codebook_rows = 128;
    HostWeight host_weight               = make_patterned(kRank, kHidden, seed);
    DeviceWeight device_weight(std::move(host_weight));

    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 1.0F;
    input_projection::DevicePackedWeight pred_packed(quantized_weight::make_patterned_weight(
        QType::NVFP4, codebook_rows, kRank, seed + 6, options));
    input_projection::DevicePackedWeight succ_packed(quantized_weight::make_patterned_weight(
        QType::NVFP4, codebook_rows, kRank, seed + 8, options));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens * batch);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens * batch);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * codebook_rows);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * codebook_rows);
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    fill_uniform(logits, seed + 10, -8.0f, 8.0f);
    fill_uniform(hidden, seed + 12, -1.0f, 1.0f);
    round_to_bf16(logits);
    round_to_bf16(hidden);
    for (std::int32_t b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)] = (19 + b * 11) % vocab;
    }
    for (std::int32_t token = 0; token < codebook_rows; ++token) {
        for (std::int32_t rank = 0; rank < kRank; ++rank) {
            const std::size_t index =
                static_cast<std::size_t>(token) * kRank + static_cast<std::size_t>(rank);
            pred[index] = static_cast<float>(
                quantized_weight::logical_weight_fp64(pred_packed.host, token, rank));
            succ[index] = static_cast<float>(
                quantized_weight::logical_weight_fp64(succ_packed.host, token, rank));
        }
    }
    round_to_bf16(pred);
    round_to_bf16(succ);

    const auto expected = path_oracle(logits, hidden, device_weight.host, pred, succ, anchors,
                                      vocab, tokens, batch, codebook_rows);

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(anchors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * batch *
                                    sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_path.fill(0xcd);

    Tensor logits_t = batch == 1
                          ? Tensor(device_logits.data(), DType::BF16, {vocab, tokens})
                          : Tensor(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t = batch == 1
                          ? Tensor(device_hidden.data(), DType::BF16, {kHidden, tokens})
                          : Tensor(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor dummy_code;
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor path_t = batch == 1 ? Tensor(device_path.data(), DType::I32, {tokens})
                               : Tensor(device_path.data(), DType::I32, {tokens, batch});
    Weight pred_w = pred_packed.view();
    Weight succ_w = succ_packed.view();

    const std::size_t workspace_bytes = ops::dflash2_path_select_workspace_capacity_bytes(
        QType::BF16_CTRL, kHidden, tokens, tokens, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    call_path_select(logits_t, hidden_t, device_weight.view(), dummy_code, dummy_code, anchors_t,
                     batch, 0.0f, 0ull, path_t, workspace, nullptr, nullptr, &pred_w, &succ_w);
    cuda_synchronize();

    int failures = verify_exact(
        label,
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens) * batch),
        expected);
    failures += device_path.verify_guards("dflash2_path_select NVFP4 codebook path");
    failures += pred_packed.verify_preserved("dflash2_path_select NVFP4 pred codebook");
    failures += succ_packed.verify_preserved("dflash2_path_select NVFP4 succ codebook");
    return failures;
}

int run_mixed_temperature_batch_case() {
    constexpr std::int32_t vocab  = 32;
    constexpr std::int32_t tokens = 2;
    constexpr std::int32_t batch  = 2;
    HostWeight host_weight        = make_patterned(kRank, kHidden, 61u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens * batch, -12.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens * batch, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t col =
                (static_cast<std::size_t>(b) * tokens + t) * static_cast<std::size_t>(vocab);
            for (std::int32_t c = 0; c < kTopK; ++c) {
                logits[col + static_cast<std::size_t>(c)] =
                    8.0f - 0.05f * static_cast<float>(c) - 0.2f * static_cast<float>(b);
            }
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    round_to_bf16(pred);
    round_to_bf16(succ);
    std::vector<std::int32_t> anchors{3, 5};

    const auto expected = path_oracle(logits, hidden, device_weight.host, pred, succ, anchors,
                                      vocab, tokens, batch, vocab);

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(anchors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * batch *
                                    sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_path.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    const std::array<std::int32_t, 2> logical_positions{100, 200};
    GuardedDeviceBuffer device_positions(logical_positions.size() * sizeof(std::int32_t));
    device_positions.copy_from_host(logical_positions.data(), device_positions.bytes());
    Tensor positions_t(device_positions.data(), DType::I32, {batch});
    Tensor path_t(device_path.data(), DType::I32, {tokens, batch});
    std::vector<ops::SamplingConfig> configs(2);
    configs[0].temperature = 0.7f;
    configs[0].seed        = 42ull;
    configs[1].temperature = 0.0f;
    configs[1].seed        = 0ull;
    GuardedDeviceBuffer device_configs(configs.size() * sizeof(ops::SamplingConfig));
    device_configs.copy_from_host(configs.data(), device_configs.bytes());
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, batch)));
    ops::dflash2_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t,
                             positions_t,
                             reinterpret_cast<const ops::SamplingConfig*>(device_configs.data()),
                             path_t, workspace, nullptr);
    cuda_synchronize();

    const auto got =
        from_device<std::int32_t>(device_path.data(), static_cast<std::size_t>(tokens) * batch);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::int32_t sampled = got[static_cast<std::size_t>(t)];
        const std::int32_t greedy  = got[static_cast<std::size_t>(tokens) + t];
        if (sampled < 0 || sampled >= kTopK) {
            std::cerr << "dflash2_path_select mixed-temp: sampled row token outside top-16\n";
            return 1;
        }
        if (greedy != expected[static_cast<std::size_t>(tokens) + t]) {
            std::cerr
                << "dflash2_path_select mixed-temp: greedy row used another row's temperature\n";
            return 1;
        }
    }
    return device_path.verify_guards("dflash2_path_select mixed-temp path");
}

int run_nvfp4_projection_oracle() {
    constexpr std::int32_t vocab  = 64;
    constexpr std::int32_t tokens = 4;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 1.0F;
    input_projection::DevicePackedWeight device_weight(
        quantized_weight::make_patterned_weight(QType::NVFP4, kRank, kHidden, 41u, options));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab);
    std::vector<std::int32_t> anchors{7};
    fill_uniform(logits, 43u, -8.0f, 8.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t col = static_cast<std::size_t>(t) * vocab;
        for (std::int32_t v = 0; v < vocab; ++v) { logits[col + v] = -12.0f; }
        logits[col + static_cast<std::size_t>((t * 3 + 5) % vocab)] = 8.0f;
    }
    fill_uniform(hidden, 47u, -1.0f, 1.0f);
    fill_uniform(pred, 53u, -0.5f, 0.5f);
    fill_uniform(succ, 59u, -0.5f, 0.5f);
    round_to_bf16(logits);
    round_to_bf16(hidden);
    round_to_bf16(pred);
    round_to_bf16(succ);

    std::vector<std::int32_t> expected(static_cast<std::size_t>(tokens));
    int prev = anchors[0];
    for (std::int32_t t = 0; t < tokens; ++t) {
        std::vector<float> top_val(static_cast<std::size_t>(kTopK),
                                   -std::numeric_limits<float>::infinity());
        std::vector<int> top_idx(static_cast<std::size_t>(kTopK), 0x7fffffff);
        const std::size_t logit_col = static_cast<std::size_t>(t) * vocab;
        for (std::int32_t v = 0; v < vocab; ++v) {
            insert_topk(top_val, top_idx, logits[logit_col + v], v);
        }
        std::vector<float> column(static_cast<std::size_t>(kHidden));
        const std::size_t hid_col = static_cast<std::size_t>(t) * kHidden;
        for (std::int32_t d = 0; d < kHidden; ++d) {
            column[static_cast<std::size_t>(d)] = hidden[hid_col + d];
        }
        std::vector<double> h(static_cast<std::size_t>(kRank));
        for (std::int32_t r = 0; r < kRank; ++r) {
            h[static_cast<std::size_t>(r)] =
                quantized_weight::dot_fp64(device_weight.host, r, column.data(), kHidden);
        }
        int best_id    = top_idx[0];
        double best_sc = 0.0;
        for (std::int32_t c = 0; c < kTopK; ++c) {
            const int cand             = top_idx[static_cast<std::size_t>(c)];
            double acc                 = static_cast<double>(top_val[static_cast<std::size_t>(c)]);
            const std::size_t pred_row = static_cast<std::size_t>(prev) * kRank;
            const std::size_t succ_row = static_cast<std::size_t>(cand) * kRank;
            for (std::int32_t r = 0; r < kRank; ++r) {
                acc += (static_cast<double>(pred[pred_row + r]) * h[static_cast<std::size_t>(r)]) *
                       static_cast<double>(succ[succ_row + r]);
            }
            if (c == 0 || acc > best_sc || (acc == best_sc && cand < best_id)) {
                best_sc = acc;
                best_id = cand;
            }
        }
        expected[static_cast<std::size_t>(t)] = best_id;
        prev                                  = best_id;
    }

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(static_cast<std::size_t>(tokens) * sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors.data(), sizeof(std::int32_t));
    device_path.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor path_t(device_path.data(), DType::I32, {tokens});
    const std::size_t workspace_bytes =
        ops::dflash2_path_select_workspace_capacity_bytes(QType::NVFP4, kHidden, tokens, tokens, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, 1, 0.0f,
                     0ull, path_t, workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact("dflash2_path_select NVFP4 projection greedy T=4 V=64",
                                from_device<std::int32_t>(device_path.data(), tokens), expected);
    failures += device_path.verify_guards("dflash2_path_select NVFP4 projection path");
    failures += device_weight.verify_preserved("dflash2_path_select NVFP4 projection");
    return failures;
}

std::uint8_t encode_e4m3fn_nonneg(float value) {
    if (!(value > 0.0f)) { return 0; }
    std::uint8_t best = 0;
    float best_err    = value;
    for (int word = 1; word <= 0x7e; ++word) {
        const float decoded = static_cast<float>(
            quantized_weight::detail::decode_e4m3fn(static_cast<std::uint8_t>(word)));
        const float err = std::fabs(decoded - value);
        if (err < best_err) {
            best     = static_cast<std::uint8_t>(word);
            best_err = err;
        }
    }
    return best;
}

std::uint8_t encode_e2m1_nibble(float value) {
    constexpr float kMags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float ax           = std::fabs(value);
    int best                 = 0;
    float best_err           = std::fabs(kMags[0] - ax);
    for (int i = 1; i < 8; ++i) {
        const float err = std::fabs(kMags[i] - ax);
        if (err < best_err) {
            best     = i;
            best_err = err;
        }
    }
    return static_cast<std::uint8_t>(best | (value < 0.0f ? 0x08 : 0));
}

quantized_weight::PackedWeight pack_dflash2_nvfp4_codebook(const std::vector<float>& token_major,
                                                           std::int32_t rows) {
    constexpr float kE2M1Max = 6.0f;
    constexpr float kE4M3Max = 448.0f;
    if (rows <= 0 || (rows % 128) != 0 ||
        token_major.size() != static_cast<std::size_t>(rows) * kRank) {
        throw std::invalid_argument("DFlash2 NVFP4 codebook pack: expected [rows,256] token-major");
    }
    float amax = 0.0f;
    for (float value : token_major) { amax = std::max(amax, std::fabs(value)); }
    const float divisor = amax == 0.0f ? 1.0f : (kE2M1Max * kE4M3Max) / amax;

    quantized_weight::PackedWeight packed;
    packed.code_plane_bytes   = static_cast<std::uint64_t>(rows) * kRank / 2;
    packed.scale_plane_offset = quantized_weight::detail::align_up_size(
        static_cast<std::size_t>(packed.code_plane_bytes), 256);
    packed.scale_plane_bytes     = static_cast<std::uint64_t>(rows) * kRank / 16;
    packed.weight_divisor_offset = packed.scale_plane_offset + packed.scale_plane_bytes;
    packed.payload.assign(static_cast<std::size_t>(packed.weight_divisor_offset) + 4U, 0);

    constexpr int kGroup = 16;
    const int k_tiles    = kRank / 64;
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::int32_t row_tile  = row / 128;
        const std::int32_t row_inner = row % 128;
        for (int group = 0; group < kRank / kGroup; ++group) {
            const std::size_t group_base =
                static_cast<std::size_t>(row) * kRank + static_cast<std::size_t>(group) * kGroup;
            float group_amax = 0.0f;
            for (int i = 0; i < kGroup; ++i) {
                group_amax = std::max(group_amax, std::fabs(token_major[group_base + i]));
            }
            const float scale_fp32 =
                std::min(kE4M3Max, std::max(0.0f, group_amax * divisor / kE2M1Max));
            const std::uint8_t scale_word = encode_e4m3fn_nonneg(scale_fp32);
            const float decoded =
                static_cast<float>(quantized_weight::detail::decode_e4m3fn(scale_word));
            const float safe                                     = decoded > 0.0f ? decoded : 1.0f;
            const int scale_tile                                 = group / 4;
            const int scale_lane                                 = group % 4;
            packed.payload[packed.scale_plane_offset +
                           static_cast<std::size_t>(row_tile * k_tiles + scale_tile) * 512U +
                           static_cast<std::size_t>(row_inner % 32) * 16U +
                           static_cast<std::size_t>(row_inner / 32) * 4U +
                           static_cast<std::size_t>(scale_lane)] = scale_word;
            for (int i = 0; i < kGroup; i += 2) {
                const float lo = token_major[group_base + i] * divisor / safe;
                const float hi = token_major[group_base + i + 1] * divisor / safe;
                packed.payload[static_cast<std::size_t>(row) * (kRank / 2) +
                               static_cast<std::size_t>(group * (kGroup / 2) + i / 2)] =
                    static_cast<std::uint8_t>(encode_e2m1_nibble(lo) |
                                              (encode_e2m1_nibble(hi) << 4));
            }
        }
    }
    quantized_weight::detail::store_u32_le(packed.payload, packed.weight_divisor_offset,
                                           quantized_weight::detail::float_bits(divisor));
    packed.weight.qtype                = QType::NVFP4;
    packed.weight.layout               = QuantLayout::BlockScaleK16M128x4;
    packed.weight.scale_dtype          = DType::FP8_E4M3FN;
    packed.weight.payload              = packed.payload.data();
    packed.weight.payload_bytes        = packed.payload.size();
    packed.weight.qdata                = packed.payload.data();
    packed.weight.scales               = packed.payload.data() + packed.scale_plane_offset;
    packed.weight.group_size           = 16;
    packed.weight.group                = 16;
    packed.weight.ndim                 = 2;
    packed.weight.shape[0]             = rows;
    packed.weight.shape[1]             = kRank;
    packed.weight.shape[2]             = 1;
    packed.weight.shape[3]             = 1;
    packed.weight.padded_shape[0]      = rows;
    packed.weight.padded_shape[1]      = kRank;
    packed.weight.padded_shape[2]      = 1;
    packed.weight.padded_shape[3]      = 1;
    packed.weight.n                    = rows;
    packed.weight.k                    = kRank;
    packed.weight.weight_scale_divisor = divisor;
    packed.weight.input_scale_divisor  = 1.0F;
    return packed;
}

int run_nvfp4_codebook_matches_bf16_accept(const char* label, std::int32_t tokens,
                                           std::int32_t batch, std::uint32_t seed) {
    constexpr std::int32_t vocab = 128;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 1.0F;
    input_projection::DevicePackedWeight projection(
        quantized_weight::make_patterned_weight(QType::NVFP4, kRank, kHidden, seed, options));

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens * batch);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens * batch);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab);
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    fill_uniform(logits, seed + 3, -4.0f, 4.0f);
    fill_uniform(hidden, seed + 5, -1.0f, 1.0f);
    fill_uniform(pred, seed + 7, -0.5f, 0.5f);
    fill_uniform(succ, seed + 9, -0.5f, 0.5f);
    round_to_bf16(logits);
    round_to_bf16(hidden);
    round_to_bf16(pred);
    round_to_bf16(succ);
    for (std::int32_t b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)] = (17 + b * 13) % vocab;
    }

    input_projection::DevicePackedWeight pred_q(pack_dflash2_nvfp4_codebook(pred, vocab));
    input_projection::DevicePackedWeight succ_q(pack_dflash2_nvfp4_codebook(succ, vocab));
    Weight pred_w = pred_q.view();
    Weight succ_w = succ_q.view();

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(anchors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_bf16(static_cast<std::size_t>(tokens) * batch *
                                    sizeof(std::int32_t));
    GuardedDeviceBuffer device_nvfp4(static_cast<std::size_t>(tokens) * batch *
                                     sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_bf16.fill(0xcd);
    device_nvfp4.fill(0xcd);

    Tensor logits_t = batch == 1
                          ? Tensor(device_logits.data(), DType::BF16, {vocab, tokens})
                          : Tensor(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t = batch == 1
                          ? Tensor(device_hidden.data(), DType::BF16, {kHidden, tokens})
                          : Tensor(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor dummy;
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor bf16_path  = batch == 1 ? Tensor(device_bf16.data(), DType::I32, {tokens})
                                   : Tensor(device_bf16.data(), DType::I32, {tokens, batch});
    Tensor nvfp4_path = batch == 1 ? Tensor(device_nvfp4.data(), DType::I32, {tokens})
                                   : Tensor(device_nvfp4.data(), DType::I32, {tokens, batch});
    const std::size_t workspace_bytes = ops::dflash2_path_select_workspace_capacity_bytes(
        QType::NVFP4, kHidden, tokens, tokens, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    call_path_select(logits_t, hidden_t, projection.view(), pred_t, succ_t, anchors_t, batch, 0.0f,
                     0ull, bf16_path, workspace, nullptr);
    call_path_select(logits_t, hidden_t, projection.view(), dummy, dummy, anchors_t, batch, 0.0f,
                     0ull, nvfp4_path, workspace, nullptr, nullptr, &pred_w, &succ_w);
    cuda_synchronize();

    const std::size_t count   = static_cast<std::size_t>(tokens) * batch;
    const auto bf16_path_ids  = from_device<std::int32_t>(device_bf16.data(), count);
    const auto nvfp4_path_ids = from_device<std::int32_t>(device_nvfp4.data(), count);
    std::size_t path_mismatch = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (nvfp4_path_ids[i] != bf16_path_ids[i]) { ++path_mismatch; }
        if (nvfp4_path_ids[i] < 0 || nvfp4_path_ids[i] >= vocab || bf16_path_ids[i] < 0 ||
            bf16_path_ids[i] >= vocab) {
            std::cerr << label << ": path token out of vocab\n";
            return 1;
        }
    }
    std::cerr << label << ": " << (count - path_mismatch) << '/' << count
              << " greedy path tokens match BF16 codebook\n";
    int failures = 0;
    failures += device_bf16.verify_guards("dflash2_path_select BF16 codebook path");
    failures += device_nvfp4.verify_guards("dflash2_path_select NVFP4 codebook path");
    if (batch != 1) { return failures; }

    constexpr std::int32_t width = 6;
    constexpr std::int32_t e     = 40;
    GuardedDeviceBuffer device_frontiers(sizeof(std::int32_t));
    GuardedDeviceBuffer device_ids_bf16(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_ids_nvfp4(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_parent_bf16(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_parent_nvfp4(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_cache(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_rope(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_mask(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_valid_bf16(sizeof(std::int32_t));
    GuardedDeviceBuffer device_valid_nvfp4(sizeof(std::int32_t));
    device_frontiers.copy_from_host(&e, sizeof(e));
    Tensor frontiers_t(device_frontiers.data(), DType::I32, {1});
    Tensor ids_bf16_t(device_ids_bf16.data(), DType::I32, {width, 1});
    Tensor ids_nvfp4_t(device_ids_nvfp4.data(), DType::I32, {width, 1});
    Tensor parent_bf16_t(device_parent_bf16.data(), DType::I32, {width, 1});
    Tensor parent_nvfp4_t(device_parent_nvfp4.data(), DType::I32, {width, 1});
    Tensor cache_t(device_cache.data(), DType::I32, {width, 1});
    Tensor rope_t(device_rope.data(), DType::I32, {width, 1});
    Tensor mask_t(device_mask.data(), DType::I32, {width, 1});
    Tensor valid_bf16_t(device_valid_bf16.data(), DType::I32, {1});
    Tensor valid_nvfp4_t(device_valid_nvfp4.data(), DType::I32, {1});
    ops::dflash2_tree_select(logits_t, hidden_t, projection.view(), pred_t, succ_t, anchors_t,
                             frontiers_t, ids_bf16_t, parent_bf16_t, cache_t, rope_t, mask_t,
                             valid_bf16_t, workspace, nullptr);
    ops::dflash2_tree_select(logits_t, hidden_t, projection.view(), dummy, dummy, anchors_t,
                             frontiers_t, ids_nvfp4_t, parent_nvfp4_t, cache_t, rope_t, mask_t,
                             valid_nvfp4_t, workspace, nullptr, nullptr, &pred_w, &succ_w);
    cuda_synchronize();
    const auto tree_bf16      = from_device<std::int32_t>(device_ids_bf16.data(), width);
    const auto tree_nvfp4     = from_device<std::int32_t>(device_ids_nvfp4.data(), width);
    std::size_t tree_mismatch = 0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(width); ++i) {
        if (tree_nvfp4[i] != tree_bf16[i]) { ++tree_mismatch; }
    }
    std::cerr << label << " tree W=6: " << (static_cast<std::size_t>(width) - tree_mismatch) << '/'
              << width << " packed ids match BF16 codebook\n";
    failures += device_ids_bf16.verify_guards("dflash2_tree_select BF16 codebook ids");
    failures += device_ids_nvfp4.verify_guards("dflash2_tree_select NVFP4 codebook ids");
    return failures;
}

// ---------------------------------------------------------------------------
// Content-level tree-select oracle.
//
// The structural tree tests above (run_tree_layout_case / run_tree_compact_case)
// use a zero codebook and a zero hidden, so every (parent, cand) pair scores
// identically and only the *structural* invariants (prefix-closed parent, mask
// closure, cache/rope slots, live count) are exercised. The content of the
// node selection -- which token actually lands in which tree node, via the real
// Markov score -- is checked here. This oracle rebuilds the best-first tree in FP64
// on the host (each parent's 16 children scored by unary + Markov, log-softmax
// normalized per parent; repeatedly pop the frontier node of greatest path
// log-probability) and emits it in depth-first preorder with children in
// descending path log-probability, then compares the full packed tree.
//
// The inputs are deliberately well-separated so the top-2 frontier choice is
// unambiguous regardless of the kernel's FP32/BF16 accumulation order:
//   pred_code[token, r] = prime[token]          (unique per token, all r)
//   succ_code[token, r] = token + 1             (unique per token, all r)
//   W_h[r, 0] = 1, W_h[r, k>0] = 0  and  hidden[0] = 1, hidden[k>0] = 0
//     => hidden projection h[r] = 1 exactly for every r
// so the Markov score for (parent, cand) is exactly
//   unary[cand] + kRank * prime[parent] * (cand + 1),
// which is strictly separated across (parent, cand) pairs.

struct TreeContentOracle {
    std::vector<std::int32_t> ids;
    std::vector<std::int32_t> parent;
    std::vector<std::int32_t> cache;
    std::vector<std::int32_t> rope;
    std::vector<std::int32_t> mask;
    std::int32_t valid = 0;
};

TreeContentOracle tree_content_oracle(const std::vector<float>& logits,
                                      const std::vector<float>& pred,
                                      const std::vector<float>& succ, std::int32_t anchor,
                                      std::int32_t frontier, std::int32_t vocab,
                                      std::int32_t tokens, std::int32_t width,
                                      double hidden_scale = 1.0, double temperature = 1.0) {
    // Nodes in pop order: token id, parent node, depth, path log-probability.
    std::vector<std::int32_t> node_id{anchor};
    std::vector<std::int32_t> node_parent{-1};
    std::vector<std::int32_t> node_depth{0};
    std::vector<double> node_logp{0.0};

    auto top16 = [&](std::int32_t t) {
        std::vector<float> tv(kTopK, -std::numeric_limits<float>::infinity());
        std::vector<int> ti(kTopK, 0x7fffffff);
        const std::size_t col = static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab);
        for (std::int32_t v = 0; v < vocab; ++v) {
            insert_topk(tv, ti, logits[col + static_cast<std::size_t>(v)], v);
        }
        return std::pair<std::vector<float>, std::vector<int>>(std::move(tv), std::move(ti));
    };
    // The fixtures force the hidden projection h = 1 exactly; the Markov sum is evaluated
    // generically over the kRank ranks.
    std::vector<double> hidden_proj(kRank, hidden_scale);

    struct Entry {
        double logp;
        std::int32_t cand;
        std::int32_t parent;
        std::int32_t depth;
    };

    std::vector<Entry> pool;
    const auto expand = [&](std::int32_t node) {
        const std::int32_t t = node_depth[static_cast<std::size_t>(node)];
        if (t >= tokens) { return; }
        const auto [top_val, top_idx] = top16(t);
        std::vector<double> score(kTopK);
        const int parent_token = node_id[static_cast<std::size_t>(node)];
        for (int c = 0; c < kTopK; ++c) {
            const int cand = top_idx[static_cast<std::size_t>(c)];
            double markov  = 0.0;
            for (std::int32_t r = 0; r < kRank; ++r) {
                markov +=
                    (static_cast<double>(pred[static_cast<std::size_t>(parent_token) * kRank + r]) *
                     hidden_proj[static_cast<std::size_t>(r)]) *
                    static_cast<double>(succ[static_cast<std::size_t>(cand) * kRank + r]);
            }
            score[static_cast<std::size_t>(c)] =
                (static_cast<double>(top_val[static_cast<std::size_t>(c)]) + markov) / temperature;
        }
        const double mx = *std::max_element(score.begin(), score.end());
        double sum      = 0.0;
        for (double v : score) { sum += std::exp(v - mx); }
        const double lse = mx + std::log(sum);
        for (int c = 0; c < kTopK; ++c) {
            pool.push_back({node_logp[static_cast<std::size_t>(node)] +
                                score[static_cast<std::size_t>(c)] - lse,
                            top_idx[static_cast<std::size_t>(c)], node, t + 1});
        }
    };
    expand(0);
    while (static_cast<std::int32_t>(node_id.size()) < width && !pool.empty()) {
        std::size_t best = 0;
        for (std::size_t i = 1; i < pool.size(); ++i) {
            if (pool[i].logp > pool[best].logp ||
                (pool[i].logp == pool[best].logp && pool[i].cand < pool[best].cand)) {
                best = i;
            }
        }
        const Entry e = pool[best];
        pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(best));
        node_id.push_back(e.cand);
        node_parent.push_back(e.parent);
        node_depth.push_back(e.depth);
        node_logp.push_back(e.logp);
        expand(static_cast<std::int32_t>(node_id.size()) - 1);
    }
    const auto out_n = static_cast<std::int32_t>(node_id.size());

    // Depth-first preorder, children in descending path log-probability.
    std::vector<std::int32_t> order;
    std::vector<std::int32_t> column_of(node_id.size(), -1);
    const auto visit = [&](auto&& self, std::int32_t node) -> void {
        column_of[static_cast<std::size_t>(node)] = static_cast<std::int32_t>(order.size());
        order.push_back(node);
        std::vector<std::int32_t> kids;
        for (std::int32_t c = 1; c < out_n; ++c) {
            if (node_parent[static_cast<std::size_t>(c)] == node) { kids.push_back(c); }
        }
        std::stable_sort(kids.begin(), kids.end(), [&](std::int32_t x, std::int32_t y) {
            return node_logp[static_cast<std::size_t>(x)] > node_logp[static_cast<std::size_t>(y)];
        });
        for (std::int32_t kid : kids) { self(self, kid); }
    };
    visit(visit, 0);

    TreeContentOracle out;
    out.ids.resize(width);
    out.parent.resize(width);
    out.cache.resize(width);
    out.rope.resize(width);
    out.mask.resize(width);
    const std::int32_t last = out_n > 0 ? out_n - 1 : 0;
    for (std::int32_t i = 0; i < width; ++i) {
        if (i < out_n) {
            const std::int32_t n                 = order[static_cast<std::size_t>(i)];
            out.ids[static_cast<std::size_t>(i)] = node_id[static_cast<std::size_t>(n)];
            out.parent[static_cast<std::size_t>(i)] =
                i == 0
                    ? -1
                    : column_of[static_cast<std::size_t>(node_parent[static_cast<std::size_t>(n)])];
            out.cache[static_cast<std::size_t>(i)] = frontier + i;
            out.rope[static_cast<std::size_t>(i)] =
                frontier + node_depth[static_cast<std::size_t>(n)];
            int m = 0;
            for (std::int32_t cur = n; cur >= 0; cur = node_parent[static_cast<std::size_t>(cur)]) {
                m |= 1 << column_of[static_cast<std::size_t>(cur)];
            }
            out.mask[static_cast<std::size_t>(i)] = m;
        } else {
            // Padding columns duplicate the last live column's id/parent/rope/mask, but keep
            // their own cache slot (e + col) -- matches the kernel's output convention.
            out.ids[static_cast<std::size_t>(i)]    = out.ids[static_cast<std::size_t>(last)];
            out.parent[static_cast<std::size_t>(i)] = out.parent[static_cast<std::size_t>(last)];
            out.cache[static_cast<std::size_t>(i)]  = frontier + i;
            out.rope[static_cast<std::size_t>(i)]   = out.rope[static_cast<std::size_t>(last)];
            out.mask[static_cast<std::size_t>(i)]   = out.mask[static_cast<std::size_t>(last)];
        }
    }
    out.valid = out_n;
    return out;
}

// hidden_scale (a power of two) scales the projected hidden state so Markov terms are moderate
// and the per-parent softmax temperature changes cross-parent choices. p_less_temperature > 0
// runs the row as p-less with that tree temperature. expected_out receives the packed ids.
int run_tree_content_case(const char* label, std::int32_t tokens, std::int32_t width,
                          std::int32_t anchor, std::int32_t frontier, float hidden_scale = 1.0f,
                          float p_less_temperature           = 0.0f,
                          std::vector<std::int32_t>* ids_out = nullptr) {
    constexpr std::int32_t vocab = 32;
    // The first 32 primes, so prime[token] is unique per token.
    const std::int32_t prime[vocab] = {
        2,  3,  5,  7,  11, 13, 17, 19, 23, 29,  31,  37,  41,  43,  47,  53,
        59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
    };
    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens, 0.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    for (std::int32_t t = 0; t < tokens; ++t) {
        const std::size_t col = static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab);
        for (std::int32_t v = 0; v < vocab; ++v) {
            logits[col + static_cast<std::size_t>(v)] = static_cast<float>(v);
        }
        // hidden[0] = hidden_scale for every draft column, rest zero -> h = hidden_scale exactly.
        hidden[static_cast<std::size_t>(t) * kHidden + 0] = hidden_scale;
    }
    for (std::int32_t token = 0; token < vocab; ++token) {
        for (std::int32_t r = 0; r < kRank; ++r) {
            pred[static_cast<std::size_t>(token) * kRank + static_cast<std::size_t>(r)] =
                static_cast<float>(prime[token]);
            succ[static_cast<std::size_t>(token) * kRank + static_cast<std::size_t>(r)] =
                static_cast<float>(token + 1);
        }
    }
    round_to_bf16(logits);
    round_to_bf16(hidden);
    round_to_bf16(pred);
    round_to_bf16(succ);

    // W_h = identity-ish: row r has W_h[r,0] = 1, rest 0 -> h[r] = hidden[0] = 1.
    HostWeight host_weight;
    host_weight.n = kRank;
    host_weight.k = kHidden;
    host_weight.bits.assign(static_cast<std::size_t>(kRank) * kHidden, 0);
    for (std::int32_t r = 0; r < kRank; ++r) {
        host_weight.bits[static_cast<std::size_t>(r) * kHidden + 0] = f32_to_bf16(1.0f);
    }
    DeviceWeight device_weight(std::move(host_weight));

    const TreeContentOracle expected =
        tree_content_oracle(logits, pred, succ, anchor, frontier, vocab, tokens, width,
                            hidden_scale, p_less_temperature > 0.0f ? p_less_temperature : 1.0);

    ops::SamplingConfig config;
    config.temperature = 2.0f;
    config.p_less      = p_less_temperature > 0.0f ? 1 : 0;
    GuardedDeviceBuffer device_config(sizeof(ops::SamplingConfig));
    device_config.copy_from_host(&config, sizeof(config));

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer device_frontiers(sizeof(std::int32_t));
    GuardedDeviceBuffer device_ids(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_parent(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_cache(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_rope(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_mask(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_valid(sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(&anchor, sizeof(anchor));
    device_frontiers.copy_from_host(&frontier, sizeof(frontier));

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {1});
    Tensor frontiers_t(device_frontiers.data(), DType::I32, {1});
    Tensor ids_t(device_ids.data(), DType::I32, {width, 1});
    Tensor parent_t(device_parent.data(), DType::I32, {width, 1});
    Tensor cache_t(device_cache.data(), DType::I32, {width, 1});
    Tensor rope_t(device_rope.data(), DType::I32, {width, 1});
    Tensor mask_t(device_mask.data(), DType::I32, {width, 1});
    Tensor valid_t(device_valid.data(), DType::I32, {1});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, 1)));
    ops::dflash2_tree_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t,
                             frontiers_t, ids_t, parent_t, cache_t, rope_t, mask_t, valid_t,
                             workspace, nullptr, nullptr, nullptr, nullptr,
                             reinterpret_cast<const ops::SamplingConfig*>(device_config.data()),
                             p_less_temperature > 0.0f ? p_less_temperature : 1.0f);
    cuda_synchronize();

    const auto ids = from_device<std::int32_t>(device_ids.data(), width);
    if (ids_out != nullptr) { *ids_out = ids; }
    const auto parent = from_device<std::int32_t>(device_parent.data(), width);
    const auto cache  = from_device<std::int32_t>(device_cache.data(), width);
    const auto rope   = from_device<std::int32_t>(device_rope.data(), width);
    const auto mask   = from_device<std::int32_t>(device_mask.data(), width);
    const auto valid  = from_device<std::int32_t>(device_valid.data(), 1);
    int failures      = 0;
    if (valid[0] != expected.valid) {
        std::cerr << label << ": valid got " << valid[0] << " expected " << expected.valid << "\n";
        ++failures;
    }
    for (std::int32_t i = 0; i < width; ++i) {
        if (i < expected.valid &&
            (ids[static_cast<std::size_t>(i)] != expected.ids[static_cast<std::size_t>(i)] ||
             parent[static_cast<std::size_t>(i)] != expected.parent[static_cast<std::size_t>(i)])) {
            std::cerr << label << ": node " << i << " got id=" << ids[static_cast<std::size_t>(i)]
                      << " parent=" << parent[static_cast<std::size_t>(i)]
                      << " expected id=" << expected.ids[static_cast<std::size_t>(i)]
                      << " parent=" << expected.parent[static_cast<std::size_t>(i)] << "\n";
            ++failures;
        }
        if (cache[static_cast<std::size_t>(i)] != expected.cache[static_cast<std::size_t>(i)] ||
            rope[static_cast<std::size_t>(i)] != expected.rope[static_cast<std::size_t>(i)] ||
            mask[static_cast<std::size_t>(i)] != expected.mask[static_cast<std::size_t>(i)]) {
            std::cerr << label << ": cache/rope/mask mismatch at node " << i << "\n";
            ++failures;
        }
    }
    failures += device_ids.verify_guards((std::string(label) + " ids").c_str());
    return failures;
}

// Product k=7 tree verify is W=12. Chain path_select has B=2 tests; tree_select did not.
// P-less SpecInfer accepts a child whenever the sampled target token is in that row's
// packed tree, so a shared/strided tree would poison one concurrent slot while greedy
// argmax (C=3 isolation) still looks coherent.
int run_tree_batch_row_isolation_case() {
    constexpr const char* label     = "dflash2_tree_select B=2 row isolation T=7 W=12";
    constexpr std::int32_t vocab    = 32;
    constexpr std::int32_t tokens   = 7;
    constexpr std::int32_t width    = ops::kDflash2VerifyWidth;
    constexpr std::int32_t batch    = 2;
    const std::int32_t prime[vocab] = {
        2,  3,  5,  7,  11, 13, 17, 19, 23, 29,  31,  37,  41,  43,  47,  53,
        59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131,
    };
    const std::int32_t anchors[batch]   = {9, 3};
    const std::int32_t frontiers[batch] = {24, 80};

    std::vector<float> logits(static_cast<std::size_t>(vocab) * tokens * batch, 0.0f);
    std::vector<float> hidden(static_cast<std::size_t>(kHidden) * tokens * batch, 0.0f);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab, 0.0f);
    std::array<std::vector<float>, batch> row_logits{};
    for (std::int32_t b = 0; b < batch; ++b) {
        row_logits[static_cast<std::size_t>(b)].assign(static_cast<std::size_t>(vocab) * tokens,
                                                       0.0f);
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t col =
                (static_cast<std::size_t>(b) * tokens + static_cast<std::size_t>(t)) *
                static_cast<std::size_t>(vocab);
            const std::size_t row_col =
                static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab);
            for (std::int32_t v = 0; v < vocab; ++v) {
                const float logit =
                    b == 0 ? static_cast<float>(v) : static_cast<float>(vocab - 1 - v);
                logits[col + static_cast<std::size_t>(v)] = logit;
                row_logits[static_cast<std::size_t>(b)][row_col + static_cast<std::size_t>(v)] =
                    logit;
            }
            hidden[(static_cast<std::size_t>(b) * tokens + static_cast<std::size_t>(t)) *
                       static_cast<std::size_t>(kHidden) +
                   0] = 1.0f;
        }
    }
    for (std::int32_t token = 0; token < vocab; ++token) {
        for (std::int32_t r = 0; r < kRank; ++r) {
            pred[static_cast<std::size_t>(token) * kRank + static_cast<std::size_t>(r)] =
                static_cast<float>(prime[token]);
            succ[static_cast<std::size_t>(token) * kRank + static_cast<std::size_t>(r)] =
                static_cast<float>(token + 1);
        }
    }
    round_to_bf16(logits);
    for (auto& row : row_logits) { round_to_bf16(row); }
    round_to_bf16(hidden);
    round_to_bf16(pred);
    round_to_bf16(succ);

    HostWeight host_weight;
    host_weight.n = kRank;
    host_weight.k = kHidden;
    host_weight.bits.assign(static_cast<std::size_t>(kRank) * kHidden, 0);
    for (std::int32_t r = 0; r < kRank; ++r) {
        host_weight.bits[static_cast<std::size_t>(r) * kHidden + 0] = f32_to_bf16(1.0f);
    }
    DeviceWeight device_weight(std::move(host_weight));

    std::array<TreeContentOracle, batch> expected{};
    for (std::int32_t b = 0; b < batch; ++b) {
        expected[static_cast<std::size_t>(b)] =
            tree_content_oracle(row_logits[static_cast<std::size_t>(b)], pred, succ, anchors[b],
                                frontiers[b], vocab, tokens, width);
    }
    if (expected[0].ids == expected[1].ids) {
        std::cerr << label << ": oracles are not distinct; isolation would be vacuous\n";
        return 1;
    }

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_frontiers(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_ids(static_cast<std::size_t>(width) * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer device_parent(static_cast<std::size_t>(width) * batch *
                                      sizeof(std::int32_t));
    GuardedDeviceBuffer device_cache(static_cast<std::size_t>(width) * batch *
                                     sizeof(std::int32_t));
    GuardedDeviceBuffer device_rope(static_cast<std::size_t>(width) * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer device_mask(static_cast<std::size_t>(width) * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer device_valid(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors, device_anchors.bytes());
    device_frontiers.copy_from_host(frontiers, device_frontiers.bytes());

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor frontiers_t(device_frontiers.data(), DType::I32, {batch});
    Tensor ids_t(device_ids.data(), DType::I32, {width, batch});
    Tensor parent_t(device_parent.data(), DType::I32, {width, batch});
    Tensor cache_t(device_cache.data(), DType::I32, {width, batch});
    Tensor rope_t(device_rope.data(), DType::I32, {width, batch});
    Tensor mask_t(device_mask.data(), DType::I32, {width, batch});
    Tensor valid_t(device_valid.data(), DType::I32, {batch});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::dflash2_path_select_workspace_capacity_bytes(
                                       QType::BF16_CTRL, kHidden, tokens, tokens, batch)));
    ops::dflash2_tree_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t,
                             frontiers_t, ids_t, parent_t, cache_t, rope_t, mask_t, valid_t,
                             workspace, nullptr);
    cuda_synchronize();

    const auto ids =
        from_device<std::int32_t>(device_ids.data(), static_cast<std::size_t>(width) * batch);
    const auto parent =
        from_device<std::int32_t>(device_parent.data(), static_cast<std::size_t>(width) * batch);
    const auto cache =
        from_device<std::int32_t>(device_cache.data(), static_cast<std::size_t>(width) * batch);
    const auto valid = from_device<std::int32_t>(device_valid.data(), batch);
    int failures     = 0;
    for (std::int32_t b = 0; b < batch; ++b) {
        const TreeContentOracle& want = expected[static_cast<std::size_t>(b)];
        const std::size_t row         = static_cast<std::size_t>(b) * width;
        if (valid[static_cast<std::size_t>(b)] != want.valid) {
            std::cerr << label << " row " << b << ": valid got "
                      << valid[static_cast<std::size_t>(b)] << " expected " << want.valid << "\n";
            ++failures;
        }
        for (std::int32_t i = 0; i < width; ++i) {
            const std::size_t at = row + static_cast<std::size_t>(i);
            if (ids[at] != want.ids[static_cast<std::size_t>(i)] ||
                parent[at] != want.parent[static_cast<std::size_t>(i)] ||
                cache[at] != want.cache[static_cast<std::size_t>(i)]) {
                std::cerr << label << " row " << b << " col " << i << " got id=" << ids[at]
                          << " parent=" << parent[at] << " cache=" << cache[at]
                          << " expected id=" << want.ids[static_cast<std::size_t>(i)]
                          << " parent=" << want.parent[static_cast<std::size_t>(i)]
                          << " cache=" << want.cache[static_cast<std::size_t>(i)] << "\n";
                ++failures;
            }
        }
    }
    failures += device_ids.verify_guards(label);
    return failures;
}

// Column top-16 qualification. The oracle sorts each column's finite represented logits by
// (value descending, row ascending) with host float comparison, so -0 and +0 tie, subnormals stay
// distinct, and NaN/+-inf never enter; ranks past the finite count carry -inf and row = rank.
// Values are compared bit for bit, which also checks the represented sign of zero.
enum class TopkPattern {
    HeavyTail,      // random sign times 4 * -log(u): mostly distinct leaders over a dense bulk
    CoarseTies,     // values in {-1, 0, 1} with sparse 2.0 leaders tied across splits
    Constant,       // every row 3.0
    NonFinite,      // NaN payloads, +-inf, and +-max finite at split and column boundaries
    SignedZeros,    // negative bulk under interleaved -0 and +0 leaders
    FewFinite,      // five finite rows among NaN and +-inf
    AllNonFinite,   // NaN, +inf and -inf only
    Subnormal,      // zero bulk under distinct positive and negative subnormals
    ThreadPlateaus, // one value per 8-row group, so whole groups tie at the top
};

std::uint16_t topk_pattern_bits(TopkPattern pattern, std::int32_t vocab, std::int32_t row,
                                std::mt19937& rng) {
    constexpr std::uint16_t kPositiveInf = 0x7f80;
    constexpr std::uint16_t kNegativeInf = 0xff80;
    constexpr std::uint16_t kQuietNan    = 0x7fc0;
    constexpr std::uint16_t kNegativeNan = 0xffc1;
    std::uniform_real_distribution<float> bulk(-8.0f, 8.0f);
    switch (pattern) {
    case TopkPattern::HeavyTail: {
        std::uniform_real_distribution<float> unit(std::numeric_limits<float>::min(), 1.0f);
        const float magnitude = -4.0f * std::log(unit(rng));
        return f32_to_bf16((rng() & 1u) != 0 ? magnitude : -magnitude);
    }
    case TopkPattern::CoarseTies:
        if (rng() % 4096u == 0) { return f32_to_bf16(2.0f); }
        return f32_to_bf16(static_cast<float>(static_cast<int>(rng() % 3u) - 1));
    case TopkPattern::Constant:
        return f32_to_bf16(3.0f);
    case TopkPattern::NonFinite:
        if (row == vocab - 1 || row == 4096) { return 0x7f7f; }
        if (row == 4095) { return 0xff7f; }
        if (row % 97 == 0) { return row % 2 == 0 ? kQuietNan : kNegativeNan; }
        if (row % 101 == 0) { return kPositiveInf; }
        if (row % 103 == 0) { return kNegativeInf; }
        return f32_to_bf16(bulk(rng));
    case TopkPattern::SignedZeros:
        if (row % 7 == 0) { return row % 14 == 0 ? std::uint16_t{0x8000} : std::uint16_t{0}; }
        return f32_to_bf16(-1.0f - std::abs(bulk(rng)));
    case TopkPattern::FewFinite:
        if (row == 3 || row == 4095 || row == 4096 || row == vocab / 2 || row == vocab - 1) {
            return f32_to_bf16(bulk(rng));
        }
        return row % 3 == 0 ? kQuietNan : (row % 3 == 1 ? kPositiveInf : kNegativeInf);
    case TopkPattern::AllNonFinite:
        return row % 3 == 0 ? kNegativeNan : (row % 3 == 1 ? kPositiveInf : kNegativeInf);
    case TopkPattern::Subnormal:
        if (row % 5 == 0) {
            const auto magnitude = static_cast<std::uint16_t>(1u + rng() % 0x7fu);
            return row % 10 == 0 ? static_cast<std::uint16_t>(0x8000u | magnitude) : magnitude;
        }
        return 0;
    case TopkPattern::ThreadPlateaus:
        return f32_to_bf16(static_cast<float>((row / 8) % 256));
    }
    return 0;
}

struct TopkCandidates {
    std::vector<std::uint32_t> value_bits;
    std::vector<std::int32_t> ids;
};

TopkCandidates column_topk_oracle(const std::vector<std::uint16_t>& logits, std::int32_t vocab,
                                  std::size_t columns, const std::vector<std::int32_t>* token_ids) {
    TopkCandidates out;
    out.value_bits.reserve(columns * kTopK);
    out.ids.reserve(columns * kTopK);
    std::vector<std::pair<float, std::int32_t>> finite;
    for (std::size_t col = 0; col < columns; ++col) {
        finite.clear();
        for (std::int32_t row = 0; row < vocab; ++row) {
            const float value = bf16_to_f32(
                logits[col * static_cast<std::size_t>(vocab) + static_cast<std::size_t>(row)]);
            if (std::isfinite(value)) { finite.emplace_back(value, row); }
        }
        const auto kept = std::min<std::size_t>(kTopK, finite.size());
        std::partial_sort(finite.begin(), finite.begin() + static_cast<std::ptrdiff_t>(kept),
                          finite.end(), [](const auto& a, const auto& b) {
                              return a.first > b.first ||
                                     (a.first == b.first && a.second < b.second);
                          });
        for (std::int32_t rank = 0; rank < kTopK; ++rank) {
            const bool live        = static_cast<std::size_t>(rank) < kept;
            const float value      = live ? finite[static_cast<std::size_t>(rank)].first
                                          : -std::numeric_limits<float>::infinity();
            const std::int32_t row = live ? finite[static_cast<std::size_t>(rank)].second : rank;
            std::uint32_t bits     = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            out.value_bits.push_back(bits);
            out.ids.push_back(token_ids != nullptr ? (*token_ids)[static_cast<std::size_t>(row)]
                                                   : row);
        }
    }
    return out;
}

// Calls the column top-16 directly so values are checked exactly; the public Op exposes them only
// through the selector softmax. element_offset > 0 misaligns the logits base, which selects the
// row-by-row load route at a vocabulary that is otherwise vector loaded.
int run_column_topk_case(const char* label, TopkPattern pattern, std::int32_t vocab,
                         std::int32_t tokens, std::int32_t batch, bool token_ids = false,
                         std::size_t element_offset = 0) {
    const std::size_t columns = static_cast<std::size_t>(tokens) * batch;
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(vocab) * columns);
    for (std::size_t col = 0; col < columns; ++col) {
        std::mt19937 rng(static_cast<std::uint32_t>(0x5eed + 7919 * col));
        for (std::int32_t row = 0; row < vocab; ++row) {
            logits[col * static_cast<std::size_t>(vocab) + static_cast<std::size_t>(row)] =
                topk_pattern_bits(pattern, vocab, row, rng);
        }
    }
    std::vector<std::int32_t> ids;
    if (token_ids) {
        ids.resize(static_cast<std::size_t>(vocab));
        for (std::int32_t row = 0; row < vocab; ++row) {
            ids[static_cast<std::size_t>(row)] =
                (2 * row + 1) % ops::kDflash2PathSelectCodebookRows;
        }
    }
    const TopkCandidates expected =
        column_topk_oracle(logits, vocab, columns, token_ids ? &ids : nullptr);

    GuardedDeviceBuffer device_logits((logits.size() + element_offset) * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_ids(std::max<std::size_t>(1, ids.size()) * sizeof(std::int32_t));
    GuardedDeviceBuffer device_split(
        ops::detail::dflash2_column_topk_split_bytes(static_cast<std::int64_t>(columns)));
    GuardedDeviceBuffer device_val(columns * kTopK * sizeof(float));
    GuardedDeviceBuffer device_idx(columns * kTopK * sizeof(std::int32_t));
    device_logits.copy_from_host(logits.data(), logits.size() * sizeof(std::uint16_t),
                                 element_offset * sizeof(std::uint16_t));
    if (token_ids) { device_ids.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t)); }
    device_val.fill(0xcd);
    device_idx.fill(0xcd);

    auto* logits_base = static_cast<std::uint16_t*>(device_logits.data()) + element_offset;
    const Tensor logits_t(logits_base, DType::BF16, {vocab, tokens, batch});
    const Tensor ids_t(device_ids.data(), DType::I32, {vocab});
    ops::detail::dflash2_column_topk_launch(
        logits_t, static_cast<std::uint64_t*>(device_split.data()),
        static_cast<float*>(device_val.data()), static_cast<int*>(device_idx.data()),
        token_ids ? &ids_t : nullptr, nullptr);
    cuda_synchronize();

    const auto got_val = from_device<std::uint32_t>(device_val.data(), columns * kTopK);
    const auto got_idx = from_device<std::int32_t>(device_idx.data(), columns * kTopK);
    int failures =
        verify_exact((std::string(label) + " values").c_str(), got_val, expected.value_bits);
    failures += verify_exact((std::string(label) + " ids").c_str(), got_idx, expected.ids);
    failures += device_split.verify_guards(label);
    failures += device_val.verify_guards(label);
    failures += device_idx.verify_guards(label);
    return failures;
}

// Public Op at the Flash-Next head shape (V=248320, C=5 requests, K=3 drafts). Zero codebooks make
// every score its unary logit, so the selector ids must be the exact rank-ordered top-16 and q the
// FP64 softmax of the top-16 logits at the draft temperature; the sampled path is one of them.
int run_full_vocab_selector_case() {
    constexpr std::int32_t vocab  = 248320;
    constexpr std::int32_t tokens = 3;
    constexpr std::int32_t batch  = 5;
    constexpr float kTemperature  = 0.6f;
    constexpr PointwiseCriterion q_criterion{/*absolute*/ 2.0e-6, /*relative*/ 0.0};
    const std::size_t columns = static_cast<std::size_t>(tokens) * batch;
    HostWeight host_weight    = make_patterned(kRank, kHidden, 71u);
    DeviceWeight device_weight(std::move(host_weight));

    std::vector<std::uint16_t> logits(static_cast<std::size_t>(vocab) * columns);
    for (std::size_t col = 0; col < columns; ++col) {
        std::mt19937 rng(static_cast<std::uint32_t>(0xd1a5 + col));
        for (std::int32_t row = 0; row < vocab; ++row) {
            logits[col * static_cast<std::size_t>(vocab) + static_cast<std::size_t>(row)] =
                topk_pattern_bits(TopkPattern::HeavyTail, vocab, row, rng);
        }
    }
    const TopkCandidates expected = column_topk_oracle(logits, vocab, columns, nullptr);
    std::vector<std::uint16_t> hidden_bits(static_cast<std::size_t>(kHidden) * columns,
                                           f32_to_bf16(0.25f));
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    for (std::int32_t b = 0; b < batch; ++b) { anchors[static_cast<std::size_t>(b)] = 101 + b; }

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_codebook(static_cast<std::size_t>(kRank) * vocab *
                                        sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(anchors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(columns * sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_ids(columns * kTopK * sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_q(columns * kTopK * sizeof(float));
    device_logits.copy_from_host(logits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_codebook.fill(0);
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_path.fill(0xcd);
    device_sel_ids.fill(0xcd);
    device_sel_q.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {kHidden, tokens, batch});
    Tensor codebook_t(device_codebook.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor path_t(device_path.data(), DType::I32, {tokens, batch});
    Tensor sel_ids_t(device_sel_ids.data(), DType::I32, {kTopK, tokens, batch});
    Tensor sel_q_t(device_sel_q.data(), DType::FP32, {kTopK, tokens, batch});
    WorkspaceArena workspace(ops::dflash2_path_select_workspace_capacity_bytes(
        QType::BF16_CTRL, kHidden, tokens, tokens, batch));
    call_path_select(logits_t, hidden_t, device_weight.view(), codebook_t, codebook_t, anchors_t,
                     batch, kTemperature, 7ull, path_t, workspace, nullptr, nullptr, nullptr,
                     nullptr, &sel_ids_t, &sel_q_t);

    const auto path = from_device<std::int32_t>(device_path.data(), columns);
    const auto ids  = from_device<std::int32_t>(device_sel_ids.data(), columns * kTopK);
    const auto q    = from_device<float>(device_sel_q.data(), columns * kTopK);
    int failures =
        verify_exact("dflash2_path_select full-vocabulary selector ids", ids, expected.ids);
    std::vector<double> got_q(columns * kTopK);
    std::vector<double> expected_q(columns * kTopK);
    for (std::size_t col = 0; col < columns; ++col) {
        const std::size_t base = col * kTopK;
        double peak            = -std::numeric_limits<double>::infinity();
        std::vector<double> logit(kTopK);
        for (std::int32_t c = 0; c < kTopK; ++c) {
            float value = 0.0f;
            std::memcpy(&value, &expected.value_bits[base + static_cast<std::size_t>(c)],
                        sizeof(value));
            logit[static_cast<std::size_t>(c)] = static_cast<double>(value) / kTemperature;
            peak                               = std::max(peak, logit[static_cast<std::size_t>(c)]);
        }
        double total = 0.0;
        for (double& value : logit) {
            value = std::exp(value - peak);
            total += value;
        }
        bool path_listed = false;
        for (std::int32_t c = 0; c < kTopK; ++c) {
            const std::size_t at = base + static_cast<std::size_t>(c);
            got_q[at]            = static_cast<double>(q[at]);
            expected_q[at]       = logit[static_cast<std::size_t>(c)] / total;
            path_listed          = path_listed || (ids[at] == path[col] && q[at] > 0.0f);
        }
        if (!path_listed) {
            std::cerr << "dflash2_path_select full-vocabulary: path " << path[col]
                      << " is not a selector id with positive q at column " << col << "\n";
            ++failures;
        }
    }
    failures += verify_pointwise("dflash2_path_select full-vocabulary selector q", got_q,
                                 expected_q, q_criterion);
    failures += device_path.verify_guards("dflash2_path_select full-vocabulary path");
    failures += device_sel_ids.verify_guards("dflash2_path_select full-vocabulary selector ids");
    failures += device_sel_q.verify_guards("dflash2_path_select full-vocabulary selector q");
    return failures;
}

} // namespace

// The sampled walk's proposal distribution q is a continuous function of the hidden projection,
// so this case checks the NVFP4 projection numerically at a registered width. Per hop, the FP64
// oracle projects the represented hidden column through the exactly decoded weight, scores the
// exact top-16 shortlist with the device-drawn predecessor, and forms softmax(score / 1). Ids must
// match the shortlist exactly; q uses a pointwise bound sized for private BF16 storage of the
// projection (unit-scale scores, so about 2^-8 per score) with no non-finite values admitted.
int run_nvfp4_projection_q_oracle(std::int32_t hidden_rows, std::int32_t tokens, std::int32_t batch,
                                  std::uint32_t seed) {
    constexpr std::int32_t vocab = 96;
    constexpr PointwiseCriterion q_criterion{/*absolute*/ 1.0e-2, /*relative*/ 0.0};
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 1.0F;
    input_projection::DevicePackedWeight device_weight(
        quantized_weight::make_patterned_weight(QType::NVFP4, kRank, hidden_rows, seed, options));

    const std::size_t columns = static_cast<std::size_t>(tokens) * batch;
    std::vector<float> logits(static_cast<std::size_t>(vocab) * columns);
    std::vector<float> hidden(static_cast<std::size_t>(hidden_rows) * columns);
    std::vector<float> pred(static_cast<std::size_t>(kRank) * vocab);
    std::vector<float> succ(static_cast<std::size_t>(kRank) * vocab);
    std::vector<std::int32_t> anchors(static_cast<std::size_t>(batch));
    fill_uniform(logits, seed + 3, -1.0f, 1.0f);
    fill_uniform(hidden, seed + 5, -1.0f, 1.0f);
    fill_uniform(pred, seed + 7, -1.0f, 1.0f);
    fill_uniform(succ, seed + 9, -1.0f, 1.0f);
    round_to_bf16(logits);
    round_to_bf16(hidden);
    round_to_bf16(succ);
    for (std::int32_t b = 0; b < batch; ++b) {
        anchors[static_cast<std::size_t>(b)] = (11 + b * 7) % vocab;
    }

    // h[r, column] in FP64 from the represented hidden and the exactly decoded weight.
    std::vector<double> projected(static_cast<std::size_t>(kRank) * columns);
    double squares = 0.0;
    for (std::size_t col = 0; col < columns; ++col) {
        const float* column = hidden.data() + col * static_cast<std::size_t>(hidden_rows);
        for (std::int32_t r = 0; r < kRank; ++r) {
            const double value =
                quantized_weight::dot_fp64(device_weight.host, r, column, hidden_rows);
            projected[col * kRank + static_cast<std::size_t>(r)] = value;
            squares += value * value;
        }
    }
    // pred and succ are U(-1,1) (variance 1/3); scaling pred by 3 / (16 rms(h)) gives the 256-term
    // bilinear score unit standard deviation, comparable to the unit-range unary logits, so q is
    // neither uniform nor one-hot.
    const double rms_h = std::sqrt(squares / static_cast<double>(projected.size()));
    for (float& value : pred) { value = static_cast<float>(value * 3.0 / (16.0 * rms_h)); }
    round_to_bf16(pred);

    const auto logit_bits  = encode_bf16(logits);
    const auto hidden_bits = encode_bf16(hidden);
    const auto pred_bits   = encode_bf16(pred);
    const auto succ_bits   = encode_bf16(succ);
    GuardedDeviceBuffer device_logits(logit_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_hidden(hidden_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_pred(pred_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_succ(succ_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_anchors(anchors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_path(columns * sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_ids(columns * kTopK * sizeof(std::int32_t));
    GuardedDeviceBuffer device_sel_q(columns * kTopK * sizeof(float));
    device_logits.copy_from_host(logit_bits.data(), device_logits.bytes());
    device_hidden.copy_from_host(hidden_bits.data(), device_hidden.bytes());
    device_pred.copy_from_host(pred_bits.data(), device_pred.bytes());
    device_succ.copy_from_host(succ_bits.data(), device_succ.bytes());
    device_anchors.copy_from_host(anchors.data(), device_anchors.bytes());
    device_path.fill(0xcd);
    device_sel_ids.fill(0xcd);
    device_sel_q.fill(0xcd);

    Tensor logits_t(device_logits.data(), DType::BF16, {vocab, tokens, batch});
    Tensor hidden_t(device_hidden.data(), DType::BF16, {hidden_rows, tokens, batch});
    Tensor pred_t(device_pred.data(), DType::BF16, {kRank, vocab});
    Tensor succ_t(device_succ.data(), DType::BF16, {kRank, vocab});
    Tensor anchors_t(device_anchors.data(), DType::I32, {batch});
    Tensor path_t(device_path.data(), DType::I32, {tokens, batch});
    Tensor sel_ids_t(device_sel_ids.data(), DType::I32, {kTopK, tokens, batch});
    Tensor sel_q_t(device_sel_q.data(), DType::FP32, {kTopK, tokens, batch});
    const std::size_t workspace_bytes = ops::dflash2_path_select_workspace_capacity_bytes(
        QType::NVFP4, hidden_rows, tokens, tokens, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    call_path_select(logits_t, hidden_t, device_weight.view(), pred_t, succ_t, anchors_t, batch,
                     1.0f, 97ull, path_t, workspace, nullptr, nullptr, nullptr, nullptr, &sel_ids_t,
                     &sel_q_t);

    const auto path = from_device<std::int32_t>(device_path.data(), columns);
    const auto ids  = from_device<std::int32_t>(device_sel_ids.data(), columns * kTopK);
    const auto q    = from_device<float>(device_sel_q.data(), columns * kTopK);
    std::vector<double> got_q(columns * kTopK);
    std::vector<double> expected_q(columns * kTopK);
    int failures = 0;
    for (std::int32_t b = 0; b < batch; ++b) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const std::size_t col = static_cast<std::size_t>(b) * tokens + t;
            std::vector<float> top_val(static_cast<std::size_t>(kTopK),
                                       -std::numeric_limits<float>::infinity());
            std::vector<int> top_idx(static_cast<std::size_t>(kTopK), 0x7fffffff);
            for (std::int32_t v = 0; v < vocab; ++v) {
                insert_topk(top_val, top_idx, logits[col * vocab + static_cast<std::size_t>(v)], v);
            }
            const int prev = t == 0 ? anchors[static_cast<std::size_t>(b)] : path[col - 1];
            if (prev < 0 || prev >= vocab) {
                std::cerr << "dflash2_path_select NVFP4 q: predecessor out of vocab\n";
                return failures + 1;
            }
            std::vector<double> score(static_cast<std::size_t>(kTopK));
            double max_score = -std::numeric_limits<double>::infinity();
            for (std::int32_t c = 0; c < kTopK; ++c) {
                const auto cand = static_cast<std::size_t>(top_idx[static_cast<std::size_t>(c)]);
                double acc      = static_cast<double>(top_val[static_cast<std::size_t>(c)]);
                for (std::int32_t r = 0; r < kRank; ++r) {
                    acc += static_cast<double>(pred[static_cast<std::size_t>(prev) * kRank + r]) *
                           projected[col * kRank + static_cast<std::size_t>(r)] *
                           static_cast<double>(succ[cand * kRank + static_cast<std::size_t>(r)]);
                }
                score[static_cast<std::size_t>(c)] = acc;
                max_score                          = std::max(max_score, acc);
            }
            double total = 0.0;
            for (double& value : score) {
                value = std::exp(value - max_score);
                total += value;
            }
            bool path_listed = false;
            for (std::int32_t slot = 0; slot < kTopK; ++slot) {
                const std::size_t at = col * kTopK + static_cast<std::size_t>(slot);
                const auto found =
                    std::find(top_idx.begin(), top_idx.end(), ids[at]) - top_idx.begin();
                if (found == kTopK) {
                    std::cerr << "dflash2_path_select NVFP4 q: id " << ids[at]
                              << " is outside the top-16 shortlist\n";
                    ++failures;
                    continue;
                }
                got_q[at]      = static_cast<double>(q[at]);
                expected_q[at] = score[static_cast<std::size_t>(found)] / total;
                path_listed    = path_listed || ids[at] == path[col];
            }
            if (!path_listed) {
                std::cerr << "dflash2_path_select NVFP4 q: path token is not a selector id\n";
                ++failures;
            }
        }
    }
    const std::string label =
        "dflash2_path_select NVFP4 projection q D=" + std::to_string(hidden_rows) +
        " T=" + std::to_string(tokens) + " B=" + std::to_string(batch);
    failures += verify_pointwise(label, got_q, expected_q, q_criterion);
    failures += device_path.verify_guards("dflash2_path_select NVFP4 q path");
    failures += device_sel_ids.verify_guards("dflash2_path_select NVFP4 q selector ids");
    failures += device_sel_q.verify_guards("dflash2_path_select NVFP4 q selector q");
    failures += device_weight.verify_preserved("dflash2_path_select NVFP4 q projection");
    return failures;
}

int main() {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }

    int failures = 0;
    failures +=
        run_greedy_case("dflash2_path_select forced-greedy refinement T=2 V=256", 256, 2, 1, 11u);
    failures += run_greedy_case("dflash2_path_select p-less T=2 is greedy one-hot q V=64", 64, 4, 1,
                                13u, false, 2.0f, 1);
    failures += run_greedy_case("dflash2_path_select greedy T=1 V=64", 64, 1, 1, 13u);
    failures += run_greedy_case("dflash2_path_select greedy T=4 B=2 V=64", 64, 4, 2, 17u);
    failures += run_greedy_case("dflash2_path_select greedy T=5 B=2 V=64", 64, 5, 2, 19u);
    failures += run_greedy_case("dflash2_path_select greedy T=4 B=3 V=64", 64, 4, 3, 23u);
    failures += run_greedy_case("dflash2_path_select greedy T=5 B=3 V=64", 64, 5, 3, 29u);
    failures += run_stochastic_support_case();
    failures += run_stochastic_batch_row_invariance_case();
    failures += run_stochastic_selector_q_case();
    failures += run_mixed_temperature_batch_case();
    failures += run_shortlist_remap_case();
    failures += run_nan_logits_shortlist_case();
    failures += run_tree_layout_case(ops::kDflash2VerifyWidth);
    failures += run_tree_layout_case(6);
    failures += run_tree_compact_case();
    failures += run_tree_content_case("dflash2_tree_select content T=4 W=12 anchor=5 e=16", 4,
                                      ops::kDflash2VerifyWidth, 5, 16);
    failures += run_tree_content_case("dflash2_tree_select content T=7 W=12 anchor=9 e=24", 7,
                                      ops::kDflash2VerifyWidth, 9, 24);
    {
        // h = 2^-26 leaves the Markov term a sub-0.02 tie-breaker, so each parent's children
        // follow softmax(unary / T) with unit unary spacing: T=1.5 admits a third root child
        // that T=1 does not.
        constexpr float kScale = 1.0f / 67108864.0f;
        std::vector<std::int32_t> greedy_tree;
        std::vector<std::int32_t> p_less_tree;
        failures += run_tree_content_case("dflash2_tree_select content T=7 W=8 moderate", 7, 8, 7,
                                          32, kScale, 0.0f, &greedy_tree);
        failures += run_tree_content_case("dflash2_tree_select content T=7 W=8 p-less T=1.5", 7, 8,
                                          7, 32, kScale, 1.5f, &p_less_tree);
        if (greedy_tree == p_less_tree) {
            std::cerr << "dflash2_tree_select: p-less tree temperature left the tree unchanged\n";
            ++failures;
        }
    }
    failures += run_tree_batch_row_isolation_case();
    failures += run_nvfp4_codebook_greedy_case(
        "dflash2_path_select NVFP4 codebook greedy T=2 V=128", 2, 1, 23u);
    failures += run_nvfp4_codebook_greedy_case(
        "dflash2_path_select NVFP4 codebook greedy T=5 B=2 V=128", 5, 2, 29u);
    failures += run_nvfp4_codebook_greedy_case(
        "dflash2_path_select NVFP4 codebook greedy T=5 B=3 V=128", 5, 3, 31u);
    failures += run_nvfp4_projection_oracle();
    // The Flash-Next drafter selects k=1..7 drafts for one to twelve packed requests at D=2560.
    failures += run_nvfp4_projection_q_oracle(5120, 5, 2, 61u);
    failures += run_nvfp4_projection_q_oracle(2560, 1, 1, 63u);
    failures += run_nvfp4_projection_q_oracle(2560, 7, 1, 65u);
    failures += run_nvfp4_projection_q_oracle(2560, 3, 12, 67u);
    failures += run_nvfp4_projection_q_oracle(2560, 7, 6, 69u);
    // The Qwen4 drafter: the same draft windows and packed requests at D=2048.
    failures += run_nvfp4_projection_q_oracle(2048, 1, 1, 71u);
    failures += run_nvfp4_projection_q_oracle(2048, 7, 1, 73u);
    failures += run_nvfp4_projection_q_oracle(2048, 3, 12, 75u);
    failures += run_nvfp4_projection_q_oracle(2048, 7, 6, 77u);
    failures += run_nvfp4_codebook_matches_bf16_accept(
        "dflash2_path_select NVFP4 W_h codebook BF16 vs NVFP4 greedy T=5 V=128", 5, 1, 41u);
    failures += run_nvfp4_codebook_matches_bf16_accept(
        "dflash2_path_select NVFP4 W_h codebook BF16 vs NVFP4 greedy T=5 B=2 V=128", 5, 2, 43u);
    failures += run_nvfp4_codebook_matches_bf16_accept(
        "dflash2_path_select NVFP4 W_h codebook BF16 vs NVFP4 greedy T=5 B=3 V=128", 5, 3, 47u);
    // Column top-16 at the registered heads: Flash-Next V=248320 with C*K columns for C=1..12 and
    // K=1..3, and the 27B shortlist V=131072 with its row-to-token map; then adversarial values,
    // the row-by-row load route (odd V, misaligned base, small V), and the V=262144 bound.
    failures += run_column_topk_case("column top-16 heavy-tail V=248320 T=3 B=12",
                                     TopkPattern::HeavyTail, 248320, 3, 12);
    failures += run_column_topk_case("column top-16 heavy-tail V=248320 T=1 B=1",
                                     TopkPattern::HeavyTail, 248320, 1, 1);
    failures += run_column_topk_case("column top-16 heavy-tail V=248320 T=2 B=4",
                                     TopkPattern::HeavyTail, 248320, 2, 4);
    failures += run_column_topk_case("column top-16 shortlist V=131072 T=7 B=1",
                                     TopkPattern::HeavyTail, 131072, 7, 1, true);
    failures += run_column_topk_case("column top-16 coarse ties V=248320 T=3 B=1",
                                     TopkPattern::CoarseTies, 248320, 3, 1);
    failures += run_column_topk_case("column top-16 constant V=248320 T=1 B=2",
                                     TopkPattern::Constant, 248320, 1, 2);
    failures += run_column_topk_case("column top-16 non-finite V=248320 T=2 B=1",
                                     TopkPattern::NonFinite, 248320, 2, 1);
    failures += run_column_topk_case("column top-16 signed zeros V=248320 T=1 B=1",
                                     TopkPattern::SignedZeros, 248320, 1, 1);
    failures += run_column_topk_case("column top-16 five finite V=248320 T=1 B=1",
                                     TopkPattern::FewFinite, 248320, 1, 1);
    failures += run_column_topk_case("column top-16 five finite shortlist V=131072 T=1 B=2",
                                     TopkPattern::FewFinite, 131072, 1, 2, true);
    failures += run_column_topk_case("column top-16 subnormal V=248320 T=1 B=1",
                                     TopkPattern::Subnormal, 248320, 1, 1);
    failures += run_column_topk_case("column top-16 plateaus V=248320 T=2 B=1",
                                     TopkPattern::ThreadPlateaus, 248320, 2, 1);
    failures += run_column_topk_case("column top-16 all non-finite V=4100 T=1 B=1",
                                     TopkPattern::AllNonFinite, 4100, 1, 1);
    failures += run_column_topk_case("column top-16 odd V=248317 T=2 B=1", TopkPattern::HeavyTail,
                                     248317, 2, 1);
    failures += run_column_topk_case("column top-16 misaligned V=248320 T=1 B=3",
                                     TopkPattern::HeavyTail, 248320, 1, 3, false, 1);
    failures +=
        run_column_topk_case("column top-16 V=16 T=2 B=1", TopkPattern::HeavyTail, 16, 2, 1);
    failures += run_column_topk_case("column top-16 V=100 T=1 B=2 non-finite",
                                     TopkPattern::NonFinite, 100, 1, 2);
    failures += run_column_topk_case("column top-16 coarse ties V=262144 T=1 B=1",
                                     TopkPattern::CoarseTies, 262144, 1, 1);
    failures += run_full_vocab_selector_case();
    std::cout << (failures ? "FAIL" : "OK") << " dflash2_path_select\n";
    return failures ? 1 : 0;
}
