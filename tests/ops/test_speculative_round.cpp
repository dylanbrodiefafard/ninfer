#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

template <typename T>
void initialize(GuardedDeviceBuffer& buffer, const std::vector<T>& values) {
    buffer.copy_from_host(values.data(), values.size() * sizeof(T));
}

template <typename T>
std::vector<T> read(const GuardedDeviceBuffer& buffer, std::size_t count) {
    return from_device<T>(buffer.data(), count);
}

DeviceBuffer device_config(const ops::SamplingConfig& config) {
    return to_device(std::vector<ops::SamplingConfig>{config});
}

unsigned long long host_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

float host_sampling_uniform(unsigned long long seed, int position, int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key = host_splitmix64(key ^
                          (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
                           0xD1B54A32D192ED03ull));
    key = host_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
    return static_cast<float>(static_cast<unsigned int>(key >> 40)) * (1.0f / 16777216.0f);
}

unsigned long long seed_with_uniform_in(int position, int purpose, unsigned int sub, float lo,
                                        float hi) {
    for (unsigned long long seed = 1; seed < 200000ull; ++seed) {
        const float u = host_sampling_uniform(seed, position, purpose, sub);
        if (u >= lo && u < hi) { return seed; }
    }
    throw std::logic_error("no sampling seed in the requested uniform interval");
}

struct VerifyInputsExpected {
    std::vector<std::int32_t> verify_ids;
    std::vector<std::int32_t> positions;
};

VerifyInputsExpected verify_inputs_oracle(std::int32_t token,
                                          const std::vector<std::int32_t>& drafts,
                                          std::int32_t length) {
    VerifyInputsExpected expected;
    expected.verify_ids.reserve(drafts.size() + 1);
    expected.verify_ids.push_back(token);
    expected.verify_ids.insert(expected.verify_ids.end(), drafts.begin(), drafts.end());
    expected.positions.resize(expected.verify_ids.size());
    for (std::size_t i = 0; i < expected.positions.size(); ++i) {
        expected.positions[i] = length + static_cast<std::int32_t>(i);
    }
    return expected;
}

int prepare_verify_case(int k) {
    const std::int32_t token_value  = 70000 + k;
    const std::int32_t length_value = 1000 - k;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) drafts[static_cast<std::size_t>(i)] = 37 + 7919 * i;
    const auto expected = verify_inputs_oracle(token_value, drafts, length_value);

    DeviceBuffer d_token  = to_device<std::int32_t>({token_value});
    DeviceBuffer d_drafts = to_device(drafts);
    DeviceBuffer d_length = to_device<std::int32_t>({length_value});
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    GuardedDeviceBuffer d_verify(expected.verify_ids.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer d_positions(expected.positions.size() * sizeof(std::int32_t));
    d_verify.fill(0xcd);
    d_positions.fill(0xef);

    Tensor token(d_token.p, DType::I32, {1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor length(d_length.p, DType::I32, {1});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor verify(d_verify.data(), DType::I32, {k + 1});
    Tensor positions(d_positions.data(), DType::I32, {k + 1});
    ops::speculative_prepare_verify_inputs(token, draft_tensor, length, extent, verify, positions,
                                           nullptr);
    cuda_synchronize();

    const std::string label = "speculative prepare K=" + std::to_string(k);
    int failures =
        verify_exact((label + " verify ids").c_str(),
                     read<std::int32_t>(d_verify, expected.verify_ids.size()), expected.verify_ids);
    failures += verify_exact((label + " positions").c_str(),
                             read<std::int32_t>(d_positions, expected.positions.size()),
                             expected.positions);
    failures += verify_exact((label + " token unchanged").c_str(),
                             from_device<std::int32_t>(d_token, 1), {token_value});
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " length unchanged").c_str(),
                             from_device<std::int32_t>(d_length, 1), {length_value});
    failures += d_verify.verify_guards((label + " verify guards").c_str());
    failures += d_positions.verify_guards((label + " positions guards").c_str());
    return failures;
}

struct AcceptExpected {
    std::vector<std::int32_t> sampled;
    std::int32_t num_sampled;
    std::int32_t accepted;
    std::int32_t length;
    std::int32_t token;
};

AcceptExpected accept_state_oracle(const std::vector<std::int32_t>& drafts, std::int32_t accepted,
                                   std::int32_t terminal_token, std::int32_t initial_length) {
    const int k = static_cast<int>(drafts.size());
    if (accepted < 0 || accepted > k) {
        throw std::invalid_argument("accept oracle accepted count exceeds the draft count");
    }
    AcceptExpected expected{
        .sampled     = std::vector<std::int32_t>(static_cast<std::size_t>(k + 1), 0),
        .num_sampled = accepted + 1,
        .accepted    = accepted,
        .length      = initial_length + accepted + 1,
        .token       = terminal_token,
    };
    for (int i = 0; i < accepted; ++i) {
        expected.sampled[static_cast<std::size_t>(i)] = drafts[static_cast<std::size_t>(i)];
    }
    expected.sampled[static_cast<std::size_t>(accepted)] = terminal_token;
    return expected;
}

int execute_accept_case(const std::string& label, const std::vector<std::int32_t>& target_tokens,
                        const std::vector<std::uint16_t>& logits_bits, int physical_rows,
                        const std::vector<std::int32_t>& drafts, std::int32_t initial_length,
                        int token_domain, ops::SamplingConfig config,
                        const std::vector<std::int32_t>& initial_token_counts,
                        const AcceptExpected& expected,
                        const std::vector<std::int32_t>* selector_ids = nullptr,
                        const std::vector<float>* selector_q          = nullptr) {
    const int k              = static_cast<int>(drafts.size());
    DeviceBuffer d_targets   = to_device(target_tokens);
    DeviceBuffer d_logits    = to_device(logits_bits);
    DeviceBuffer d_drafts    = to_device(drafts);
    DeviceBuffer d_counts    = to_device(initial_token_counts);
    config.token_counts      = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config    = device_config(config);
    const auto config_before = from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig));

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    DeviceBuffer d_extent = to_device<std::int32_t>({k});
    initialize(d_length, std::vector<std::int32_t>{initial_length});
    initialize(d_token, std::vector<std::int32_t>{-1234567});
    d_sampled.fill(0x9d);
    initialize(d_num, std::vector<std::int32_t>{-11});
    initialize(d_accepted, std::vector<std::int32_t>{-13});

    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits(d_logits.p, DType::BF16, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    DeviceBuffer d_sel_ids;
    DeviceBuffer d_sel_q;
    Tensor sel_ids_t;
    Tensor sel_q_t;
    const Tensor* sel_ids_arg = nullptr;
    const Tensor* sel_q_arg   = nullptr;
    if (selector_ids != nullptr && selector_q != nullptr) {
        const int cap = static_cast<int>(selector_ids->size() / static_cast<std::size_t>(k));
        d_sel_ids     = to_device(*selector_ids);
        d_sel_q       = to_device(*selector_q);
        sel_ids_t     = Tensor(d_sel_ids.p, DType::I32, {cap, k});
        sel_q_t       = Tensor(d_sel_q.p, DType::FP32, {cap, k});
        sel_ids_arg   = &sel_ids_t;
        sel_q_arg     = &sel_q_t;
    }
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(targets, logits, draft_tensor, extent, length, token,
                                          sampled, num_sampled, accepted, token_domain,
                                          static_cast<const ops::SamplingConfig*>(d_config.p),
                                          workspace, nullptr, sel_ids_arg, sel_q_arg);
    cuda_synchronize();

    int failures = verify_exact((label + " sampled").c_str(), read<std::int32_t>(d_sampled, k + 1),
                                expected.sampled);
    failures += verify_exact((label + " num sampled").c_str(), read<std::int32_t>(d_num, 1),
                             {expected.num_sampled});
    failures += verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                             {expected.accepted});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {expected.length});
    failures +=
        verify_exact((label + " token").c_str(), read<std::int32_t>(d_token, 1), {expected.token});

    failures +=
        verify_exact((label + " target tokens unchanged").c_str(),
                     from_device<std::int32_t>(d_targets, target_tokens.size()), target_tokens);
    failures += verify_exact((label + " logits unchanged").c_str(),
                             from_device<std::uint16_t>(d_logits, logits_bits.size()), logits_bits);
    failures += verify_exact((label + " drafts unchanged").c_str(),
                             from_device<std::int32_t>(d_drafts, drafts.size()), drafts);
    failures += verify_exact((label + " config unchanged").c_str(),
                             from_device<std::uint8_t>(d_config, sizeof(ops::SamplingConfig)),
                             config_before);

    auto expected_counts = initial_token_counts;
    if (config.temperature > 0.0f) {
        for (int i = 0; i < expected.num_sampled; ++i) {
            ++expected_counts[static_cast<std::size_t>(
                expected.sampled[static_cast<std::size_t>(i)])];
        }
    }
    failures +=
        verify_exact((label + " token counts").c_str(),
                     from_device<std::int32_t>(d_counts, expected_counts.size()), expected_counts);

    failures += d_length.verify_guards((label + " length guards").c_str());
    failures += d_token.verify_guards((label + " token guards").c_str());
    failures += d_sampled.verify_guards((label + " sampled guards").c_str());
    failures += d_num.verify_guards((label + " num guards").c_str());
    failures += d_accepted.verify_guards((label + " accepted guards").c_str());
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int greedy_accept_case(int k, int accepted_count, int token_domain = 64) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        targets[static_cast<std::size_t>(i)] = 3 + 2 * i;
        if (i < k) drafts[static_cast<std::size_t>(i)] = targets[static_cast<std::size_t>(i)];
    }
    if (accepted_count < k) {
        drafts[static_cast<std::size_t>(accepted_count)] =
            targets[static_cast<std::size_t>(accepted_count)] + 1;
    }
    const std::int32_t initial_length = 200 + k;
    const auto expected               = accept_state_oracle(
        drafts, accepted_count, targets[static_cast<std::size_t>(accepted_count)], initial_length);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(token_domain) * (k + 1));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<std::uint16_t>(0x3f00u + (i % 127u));
    }
    std::vector<std::int32_t> token_counts(token_domain);
    for (int i = 0; i < token_domain; ++i) token_counts[static_cast<std::size_t>(i)] = i % 5;
    return execute_accept_case("speculative greedy K=" + std::to_string(k) +
                                   " A=" + std::to_string(accepted_count),
                               targets, logits, token_domain, drafts, initial_length, token_domain,
                               ops::SamplingConfig{}, token_counts, expected);
}

int greedy_tree_extent_case(int extent, int expected_accepted) {
    constexpr int kWidth       = 4;
    constexpr int kTokenDomain = 64;
    constexpr int kInitialLen  = 40;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{7, 10, 11, 12};
    const std::vector<std::int32_t> targets{10, 99, 0, 0};
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(kTokenDomain) * kWidth, 0x3f00u);
    std::vector<std::int32_t> token_counts(kTokenDomain, 0);

    DeviceBuffer d_targets = to_device(targets);
    DeviceBuffer d_logits  = to_device(logits);
    DeviceBuffer d_ids     = to_device(verify_ids);
    DeviceBuffer d_parent  = to_device(parent);
    DeviceBuffer d_valid   = to_device<std::int32_t>({kWidth});
    DeviceBuffer d_extent  = to_device<std::int32_t>({extent});
    DeviceBuffer d_counts  = to_device(token_counts);
    ops::SamplingConfig config{};
    config.token_counts   = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config = device_config(config);

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer d_licensed(static_cast<std::size_t>(kWidth) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_lic_count(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    GuardedDeviceBuffer d_column(sizeof(std::int32_t));
    GuardedDeviceBuffer d_path(static_cast<std::size_t>(kWidth) * sizeof(std::int32_t));
    initialize(d_length, std::vector<std::int32_t>{kInitialLen});
    initialize(d_anchors, std::vector<std::int32_t>{-1});
    d_licensed.fill(0x9d);
    initialize(d_lic_count, std::vector<std::int32_t>{-1});
    initialize(d_accepted, std::vector<std::int32_t>{-1});
    initialize(d_column, std::vector<std::int32_t>{-1});
    d_path.fill(0x9d);

    Tensor target_t(d_targets.p, DType::I32, {kWidth, 1});
    Tensor logits_t(d_logits.p, DType::BF16, {kTokenDomain, kWidth, 1});
    Tensor ids_t(d_ids.p, DType::I32, {kWidth, 1});
    Tensor parent_t(d_parent.p, DType::I32, {kWidth, 1});
    Tensor valid_t(d_valid.p, DType::I32, {1});
    Tensor extent_t(d_extent.p, DType::I32, {1});
    Tensor length_t(d_length.data(), DType::I32, {1});
    Tensor anchors_t(d_anchors.data(), DType::I32, {1});
    Tensor licensed_t(d_licensed.data(), DType::I32, {kWidth, 1});
    Tensor lic_count_t(d_lic_count.data(), DType::I32, {1});
    Tensor accepted_t(d_accepted.data(), DType::I32, {1});
    Tensor column_t(d_column.data(), DType::I32, {1});
    Tensor path_t(d_path.data(), DType::I32, {kWidth, 1});
    WorkspaceArena workspace(256);
    ops::speculative_accept_tree_drafts(
        target_t, logits_t, ids_t, parent_t, valid_t, extent_t, length_t, anchors_t, licensed_t,
        lic_count_t, accepted_t, column_t, path_t, kTokenDomain,
        static_cast<const ops::SamplingConfig*>(d_config.p), workspace, nullptr);
    cuda_synchronize();

    const std::string label =
        "tree greedy extent=" + std::to_string(extent) + " A=" + std::to_string(expected_accepted);
    const std::int32_t bonus = expected_accepted == 0 ? 10 : 99;
    std::vector<std::int32_t> want_lic(kWidth, 0);
    std::vector<std::int32_t> want_path(kWidth, 0);
    if (expected_accepted == 1) {
        want_lic[0]  = 10;
        want_lic[1]  = 99;
        want_path[0] = 0;
        want_path[1] = 1;
    } else {
        want_lic[0]  = 10;
        want_path[0] = 0;
    }
    int failures = verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                                {expected_accepted});
    failures += verify_exact((label + " licensed count").c_str(),
                             read<std::int32_t>(d_lic_count, 1), {expected_accepted + 1});
    failures += verify_exact((label + " licensed").c_str(), read<std::int32_t>(d_licensed, kWidth),
                             want_lic);
    failures +=
        verify_exact((label + " path").c_str(), read<std::int32_t>(d_path, kWidth), want_path);
    failures += verify_exact((label + " column").c_str(), read<std::int32_t>(d_column, 1),
                             {expected_accepted});
    failures += verify_exact((label + " bonus").c_str(), read<std::int32_t>(d_anchors, 1), {bonus});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {kInitialLen + expected_accepted + 1});
    return failures;
}

std::vector<std::uint16_t> peaked_column_logits(int physical_rows, int width,
                                                const std::vector<std::int32_t>& peak_by_col) {
    std::vector<float> logits(
        static_cast<std::size_t>(physical_rows) * static_cast<std::size_t>(width), -20.0f);
    for (int col = 0; col < width; ++col) {
        const int tok = peak_by_col[static_cast<std::size_t>(col)];
        if (tok >= 0 && tok < physical_rows) {
            logits[static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows) +
                   static_cast<std::size_t>(tok)] = 20.0f;
        }
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { bits[i] = f32_to_bf16(logits[i]); }
    return bits;
}

int execute_tree_case(const std::string& label, int token_domain, int physical_rows, int width,
                      const std::vector<std::int32_t>& parent, const std::vector<std::int32_t>& ids,
                      const std::vector<std::int32_t>& targets,
                      const std::vector<std::uint16_t>& logits, int extent, int valid,
                      const ops::SamplingConfig& config_in,
                      const std::vector<std::int32_t>& initial_counts,
                      const std::vector<std::int32_t>& want_lic, int want_accepted, int want_column,
                      const std::vector<std::int32_t>& want_path, int initial_length = 40) {
    DeviceBuffer d_targets     = to_device(targets);
    DeviceBuffer d_logits      = to_device(logits);
    DeviceBuffer d_ids         = to_device(ids);
    DeviceBuffer d_parent      = to_device(parent);
    DeviceBuffer d_valid       = to_device<std::int32_t>({valid});
    DeviceBuffer d_extent      = to_device<std::int32_t>({extent});
    DeviceBuffer d_counts      = to_device(initial_counts);
    ops::SamplingConfig config = config_in;
    config.token_counts        = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config      = device_config(config);

    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_anchors(sizeof(std::int32_t));
    GuardedDeviceBuffer d_licensed(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_lic_count(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    GuardedDeviceBuffer d_column(sizeof(std::int32_t));
    GuardedDeviceBuffer d_path(static_cast<std::size_t>(width) * sizeof(std::int32_t));
    initialize(d_length, std::vector<std::int32_t>{initial_length});
    initialize(d_anchors, std::vector<std::int32_t>{-1});
    d_licensed.fill(0x9d);
    initialize(d_lic_count, std::vector<std::int32_t>{-1});
    initialize(d_accepted, std::vector<std::int32_t>{-1});
    initialize(d_column, std::vector<std::int32_t>{-1});
    d_path.fill(0x9d);

    Tensor target_t(d_targets.p, DType::I32, {width, 1});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, width, 1});
    Tensor ids_t(d_ids.p, DType::I32, {width, 1});
    Tensor parent_t(d_parent.p, DType::I32, {width, 1});
    Tensor valid_t(d_valid.p, DType::I32, {1});
    Tensor extent_t(d_extent.p, DType::I32, {1});
    Tensor length_t(d_length.data(), DType::I32, {1});
    Tensor anchors_t(d_anchors.data(), DType::I32, {1});
    Tensor licensed_t(d_licensed.data(), DType::I32, {width, 1});
    Tensor lic_count_t(d_lic_count.data(), DType::I32, {1});
    Tensor accepted_t(d_accepted.data(), DType::I32, {1});
    Tensor column_t(d_column.data(), DType::I32, {1});
    Tensor path_t(d_path.data(), DType::I32, {width, 1});
    const std::size_t workspace_bytes =
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(token_domain, width, width, 1,
                                                                     1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_tree_drafts(
        target_t, logits_t, ids_t, parent_t, valid_t, extent_t, length_t, anchors_t, licensed_t,
        lic_count_t, accepted_t, column_t, path_t, token_domain,
        static_cast<const ops::SamplingConfig*>(d_config.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " accepted").c_str(), read<std::int32_t>(d_accepted, 1),
                                {want_accepted});
    failures += verify_exact((label + " licensed count").c_str(),
                             read<std::int32_t>(d_lic_count, 1), {want_accepted + 1});
    failures += verify_exact((label + " licensed").c_str(), read<std::int32_t>(d_licensed, width),
                             want_lic);
    failures +=
        verify_exact((label + " path").c_str(), read<std::int32_t>(d_path, width), want_path);
    failures +=
        verify_exact((label + " column").c_str(), read<std::int32_t>(d_column, 1), {want_column});
    failures += verify_exact((label + " anchor").c_str(), read<std::int32_t>(d_anchors, 1),
                             {want_lic[static_cast<std::size_t>(want_accepted)]});
    failures += verify_exact((label + " length").c_str(), read<std::int32_t>(d_length, 1),
                             {initial_length + want_accepted + 1});
    auto expected_counts = initial_counts;
    if (config.temperature > 0.0f) {
        for (int i = 0; i <= want_accepted; ++i) {
            ++expected_counts[static_cast<std::size_t>(want_lic[static_cast<std::size_t>(i)])];
        }
    }
    failures +=
        verify_exact((label + " token counts").c_str(),
                     from_device<std::int32_t>(d_counts, expected_counts.size()), expected_counts);
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

int greedy_tree_second_child_case(int token_domain) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{7, 10, 11, 12};
    const std::vector<std::int32_t> targets{11, 99, 50, 0};
    const auto logits = peaked_column_logits(token_domain, kWidth, {11, 99, 50, 0});
    std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    std::vector<std::int32_t> want_lic{11, 50, 0, 0};
    std::vector<std::int32_t> want_path{0, 2, 0, 0};
    return execute_tree_case("tree greedy second child V=" + std::to_string(token_domain),
                             token_domain, token_domain, kWidth, parent, verify_ids, targets,
                             logits, 7, kWidth, ops::SamplingConfig{}, counts, want_lic, 1, 2,
                             want_path);
}

int tree_sampling_membership_cases(int token_domain) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{7, 10, 11, 12};
    const std::vector<std::int32_t> targets{0, 0, 0, 0};
    ops::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k       = 1;
    cfg.seed        = 1ull;
    std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    counts[10]            = 3;
    counts[11]            = 4;
    counts[5]             = 9;
    counts[50]            = 1;
    const std::string tag = " V=" + std::to_string(token_domain);

    int failures = 0;
    {
        const auto logits = peaked_column_logits(token_domain, kWidth, {10, 50, 0, 0});
        std::vector<std::int32_t> want_lic{10, 50, 0, 0};
        std::vector<std::int32_t> want_path{0, 1, 0, 0};
        failures += execute_tree_case("tree sampling first child" + tag, token_domain, token_domain,
                                      kWidth, parent, verify_ids, targets, logits, 7, kWidth, cfg,
                                      counts, want_lic, 1, 1, want_path);
    }
    {
        const auto logits = peaked_column_logits(token_domain, kWidth, {11, 0, 50, 0});
        std::vector<std::int32_t> want_lic{11, 50, 0, 0};
        std::vector<std::int32_t> want_path{0, 2, 0, 0};
        failures += execute_tree_case("tree sampling second child" + tag, token_domain,
                                      token_domain, kWidth, parent, verify_ids, targets, logits, 7,
                                      kWidth, cfg, counts, want_lic, 1, 2, want_path);
    }
    {
        const auto logits = peaked_column_logits(token_domain, kWidth, {5, 0, 0, 0});
        std::vector<std::int32_t> want_lic{5, 0, 0, 0};
        std::vector<std::int32_t> want_path{0, 0, 0, 0};
        failures += execute_tree_case("tree sampling miss child" + tag, token_domain, token_domain,
                                      kWidth, parent, verify_ids, targets, logits, 7, kWidth, cfg,
                                      counts, want_lic, 0, 0, want_path);
    }
    {
        ops::SamplingConfig suppressed_cfg    = cfg;
        suppressed_cfg.suppressed_token_count = 1;
        suppressed_cfg.suppressed_tokens[0]   = 11;
        const auto logits = peaked_column_logits(token_domain, kWidth, {11, 0, 0, 0});
        std::vector<std::int32_t> want_lic{0, 0, 0, 0};
        std::vector<std::int32_t> want_path{0, 0, 0, 0};
        failures += execute_tree_case("tree sampling rejects suppressed draft" + tag, token_domain,
                                      token_domain, kWidth, parent, verify_ids, targets, logits, 7,
                                      kWidth, suppressed_cfg, counts, want_lic, 0, 0, want_path);
    }
    return failures;
}

int tree_sampling_presence_overlay_case(int token_domain) {
    constexpr int kWidth = 2;
    const std::vector<std::int32_t> parent{-1, 0};
    const std::vector<std::int32_t> verify_ids{0, 10};
    const std::vector<std::int32_t> targets{0, 0};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * kWidth, -20.0f);
    logits[10]                                          = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 10] = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 20] = 20.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { bits[i] = f32_to_bf16(logits[i]); }
    ops::SamplingConfig cfg{};
    cfg.temperature      = 1.0f;
    cfg.top_k            = 1;
    cfg.presence_penalty = 100.0f;
    cfg.seed             = 1ull;
    std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    std::vector<std::int32_t> want_lic{10, 20};
    std::vector<std::int32_t> want_path{0, 1};
    return execute_tree_case("tree sampling presence overlay V=" + std::to_string(token_domain),
                             token_domain, token_domain, kWidth, parent, verify_ids, targets, bits,
                             1, kWidth, cfg, counts, want_lic, 1, 1, want_path);
}

int deterministic_sampling_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) targets[static_cast<std::size_t>(i)] = 101 + i;
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + 13]                               = 30.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) logits_bits[i] = f32_to_bf16(logits[i]);

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature            = 1.0f;
    config.top_k                  = 1;
    config.top_p                  = 0.9f;
    config.min_p                  = 0.5f;
    config.seed                   = 0x123456789abcdef0ull;
    config.suppressed_token_count = 1;
    config.suppressed_tokens[0]   = 13;
    return execute_accept_case("speculative sampling deterministic support", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected);
}

int suppressed_bonus_case() {
    constexpr int token_domain = 64;
    constexpr int k            = 1;
    const std::vector<std::int32_t> drafts{7};
    const std::vector<std::int32_t> targets{7, 8};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[7]                                          = 20.0f;
    logits[9]                                          = 30.0f;
    logits[static_cast<std::size_t>(token_domain) + 8] = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 9] = 30.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    constexpr std::int32_t initial_length = 40;
    const auto expected                   = accept_state_oracle(drafts, 1, 8, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature            = 1.0f;
    config.top_k                  = 1;
    config.seed                   = 7ull;
    config.suppressed_token_count = 1;
    config.suppressed_tokens[0]   = 9;
    return execute_accept_case("speculative sampling suppresses EOS in accept and bonus", targets,
                               logits_bits, token_domain, drafts, initial_length, token_domain,
                               config, token_counts, expected);
}

int suppressed_draft_rejection_case(int token_domain) {
    constexpr int k = 1;
    const std::vector<std::int32_t> drafts{9};
    const std::vector<std::int32_t> targets{7, 8};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[7]                                          = 20.0f;
    logits[9]                                          = 30.0f;
    logits[static_cast<std::size_t>(token_domain) + 8] = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 9] = 30.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    constexpr std::int32_t initial_length = 40;
    const auto expected                   = accept_state_oracle(drafts, 0, 7, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature            = 1.0f;
    config.top_k                  = 1;
    config.seed                   = 7ull;
    config.suppressed_token_count = 1;
    config.suppressed_tokens[0]   = 9;
    return execute_accept_case("speculative sampling rejects suppressed draft V=" +
                                   std::to_string(token_domain),
                               targets, logits_bits, token_domain, drafts, initial_length,
                               token_domain, config, token_counts, expected);
}

int p_less_suppressed_bonus_case() {
    constexpr int token_domain = 64;
    constexpr int k            = 1;
    const std::vector<std::int32_t> drafts{7};
    const std::vector<std::int32_t> targets{7, 8};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[7]                                          = 20.0f;
    logits[9]                                          = 30.0f;
    logits[static_cast<std::size_t>(token_domain) + 8] = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 9] = 30.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    constexpr std::int32_t initial_length = 40;
    const auto expected                   = accept_state_oracle(drafts, 1, 8, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature            = 1.0f;
    config.p_less                 = 1;
    config.seed                   = 7ull;
    config.suppressed_token_count = 1;
    config.suppressed_tokens[0]   = 9;
    return execute_accept_case("speculative p-less suppresses EOS in accept and bonus", targets,
                               logits_bits, token_domain, drafts, initial_length, token_domain,
                               config, token_counts, expected);
}

int p_less_suppressed_draft_rejection_case(int token_domain) {
    constexpr int k = 1;
    const std::vector<std::int32_t> drafts{9};
    const std::vector<std::int32_t> targets{7, 8};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[7]                                          = 20.0f;
    logits[9]                                          = 30.0f;
    logits[static_cast<std::size_t>(token_domain) + 8] = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 9] = 30.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    constexpr std::int32_t initial_length = 40;
    const auto expected                   = accept_state_oracle(drafts, 0, 7, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature            = 1.0f;
    config.p_less                 = 1;
    config.seed                   = 7ull;
    config.suppressed_token_count = 1;
    config.suppressed_tokens[0]   = 9;
    return execute_accept_case("speculative p-less rejects suppressed draft V=" +
                                   std::to_string(token_domain),
                               targets, logits_bits, token_domain, drafts, initial_length,
                               token_domain, config, token_counts, expected);
}

int p_less_deterministic_accept_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) { targets[static_cast<std::size_t>(i)] = 101 + i; }
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 20;
    config.top_p       = 0.9f;
    config.p_less      = 1;
    config.seed        = 0x123456789abcdef0ull;
    return execute_accept_case("speculative p-less deterministic support", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected);
}

int p_less_suppressed_distractor_accept_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) { targets[static_cast<std::size_t>(i)] = 101 + i; }
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + 13]                               = 30.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature            = 1.0f;
    config.p_less                 = 1;
    config.seed                   = 0x123456789abcdef0ull;
    config.suppressed_token_count = 1;
    config.suppressed_tokens[0]   = 13;
    return execute_accept_case("speculative p-less suppresses distractor at real shape", targets,
                               logits_bits, physical_rows, drafts, initial_length, token_domain,
                               config, token_counts, expected);
}

int p_less_tree_membership_cases(int token_domain) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{7, 10, 11, 12};
    const std::vector<std::int32_t> targets{0, 0, 0, 0};
    ops::SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k       = 1;
    cfg.p_less      = 1;
    cfg.seed        = 1ull;
    std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    counts[10]            = 3;
    counts[11]            = 4;
    counts[5]             = 9;
    counts[50]            = 1;
    const std::string tag = " V=" + std::to_string(token_domain);

    int failures = 0;
    {
        const auto logits = peaked_column_logits(token_domain, kWidth, {10, 50, 0, 0});
        std::vector<std::int32_t> want_lic{10, 50, 0, 0};
        std::vector<std::int32_t> want_path{0, 1, 0, 0};
        failures += execute_tree_case("tree p-less first child" + tag, token_domain, token_domain,
                                      kWidth, parent, verify_ids, targets, logits, 7, kWidth, cfg,
                                      counts, want_lic, 1, 1, want_path);
    }
    {
        const auto logits = peaked_column_logits(token_domain, kWidth, {11, 0, 50, 0});
        std::vector<std::int32_t> want_lic{11, 50, 0, 0};
        std::vector<std::int32_t> want_path{0, 2, 0, 0};
        failures += execute_tree_case("tree p-less second child" + tag, token_domain, token_domain,
                                      kWidth, parent, verify_ids, targets, logits, 7, kWidth, cfg,
                                      counts, want_lic, 1, 2, want_path);
    }
    {
        ops::SamplingConfig suppressed_cfg    = cfg;
        suppressed_cfg.suppressed_token_count = 1;
        suppressed_cfg.suppressed_tokens[0]   = 11;
        std::vector<float> logits_f(static_cast<std::size_t>(token_domain) * kWidth, -20.0f);
        logits_f[11] = 20.0f;
        logits_f[5]  = 19.0f;
        round_to_bf16(logits_f);
        std::vector<std::uint16_t> logits(logits_f.size());
        for (std::size_t i = 0; i < logits_f.size(); ++i) { logits[i] = f32_to_bf16(logits_f[i]); }
        std::vector<std::int32_t> want_lic{5, 0, 0, 0};
        std::vector<std::int32_t> want_path{0, 0, 0, 0};
        failures += execute_tree_case("tree p-less rejects suppressed draft" + tag, token_domain,
                                      token_domain, kWidth, parent, verify_ids, targets, logits, 7,
                                      kWidth, suppressed_cfg, counts, want_lic, 0, 0, want_path);
    }
    return failures;
}

int p_less_dflash2_product_tree_multiblock_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int kWidth        = 12;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
    const std::vector<std::int32_t> verify_ids{7,      17, 7919, 65537, 131071, 200003,
                                               240001, 29, 3001, 50021, 170003, 230003};
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * kWidth, -20.0f);
    const auto set = [&](int col, int token, float value) {
        logits[static_cast<std::size_t>(col) * physical_rows + token] = value;
    };
    set(0, verify_ids[2], 20.0f);
    set(2, verify_ids[6], 20.0f);
    set(6, correction, 20.0f);
    for (int col = 0; col < kWidth; ++col) {
        set(col, token_domain, 100.0f);
        set(col, physical_rows - 1, 200.0f);
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { bits[i] = f32_to_bf16(logits[i]); }

    ops::SamplingConfig cfg{};
    cfg.temperature       = 1.0f;
    cfg.top_k             = 1;
    cfg.top_p             = 0.1f;
    cfg.min_p             = 0.9f;
    cfg.presence_penalty  = 2.0f;
    cfg.frequency_penalty = 2.0f;
    cfg.p_less            = 1;
    cfg.seed              = 0x123456789abcdef0ull;

    std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    counts[static_cast<std::size_t>(verify_ids[2])] = 3;
    counts[static_cast<std::size_t>(verify_ids[6])] = 5;
    counts[static_cast<std::size_t>(correction)]    = 7;
    std::vector<std::int32_t> want_lic(kWidth, 0);
    want_lic[0] = verify_ids[2];
    want_lic[1] = verify_ids[6];
    want_lic[2] = correction;
    std::vector<std::int32_t> want_path(kWidth, 0);
    want_path[0] = 0;
    want_path[1] = 2;
    want_path[2] = 6;
    return execute_tree_case("DFlash2 p-less tree W=12 real token-domain", token_domain,
                             physical_rows, kWidth, parent, verify_ids,
                             std::vector<std::int32_t>(kWidth, 0), bits, 7, kWidth, cfg, counts,
                             want_lic, 2, 6, want_path, 4093);
}

// Product DFlash2 is chain k=4 / W=5 / p-less T=2 / C=2. This Op case still covers
// packed-tree accept isolation: p-less tree uses the multiblock mass-finalize walk
// with one workspace replica per compact row. If that stride is wrong, row 1
// samples row 0's columns (OpenCode: one concurrent story stays coherent, the
// other emits token salad).
int p_less_tree_batch_row_isolation_case(int physical_rows, int token_domain, const char* label) {
    constexpr int kWidth = 12;
    constexpr int kBatch = 2;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
    const std::vector<std::int32_t> ids0{7, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59};
    const std::vector<std::int32_t> ids1{8, 18, 20, 24, 30, 32, 38, 42, 44, 48, 54, 60};
    constexpr int peak0[] = {19, 37, 61};
    constexpr int peak1[] = {20, 38, 62};
    for (int token : {peak0[0], peak0[1], peak0[2], peak1[0], peak1[1], peak1[2]}) {
        if (token < 0 || token >= token_domain) {
            std::cerr << label << ": peak token " << token << " outside token_domain\n";
            return 1;
        }
    }

    std::vector<std::int32_t> parent_batch;
    std::vector<std::int32_t> ids_batch;
    parent_batch.reserve(static_cast<std::size_t>(kWidth) * kBatch);
    ids_batch.reserve(static_cast<std::size_t>(kWidth) * kBatch);
    parent_batch.insert(parent_batch.end(), parent.begin(), parent.end());
    parent_batch.insert(parent_batch.end(), parent.begin(), parent.end());
    ids_batch.insert(ids_batch.end(), ids0.begin(), ids0.end());
    ids_batch.insert(ids_batch.end(), ids1.begin(), ids1.end());

    std::vector<float> logits_f(static_cast<std::size_t>(physical_rows) * kWidth * kBatch, -20.0f);
    const auto plant = [&](int row, int col, int token, float value) {
        const std::size_t base =
            (static_cast<std::size_t>(row) * kWidth + static_cast<std::size_t>(col)) *
            static_cast<std::size_t>(physical_rows);
        logits_f[base + static_cast<std::size_t>(token)] = value;
    };
    plant(0, 0, peak0[0], 20.0f);
    plant(0, 2, peak0[1], 20.0f);
    plant(0, 6, peak0[2], 20.0f);
    plant(1, 0, peak1[0], 20.0f);
    plant(1, 2, peak1[1], 20.0f);
    plant(1, 6, peak1[2], 20.0f);
    if (physical_rows > token_domain) {
        for (int row = 0; row < kBatch; ++row) {
            for (int col = 0; col < kWidth; ++col) {
                plant(row, col, token_domain, 100.0f);
                plant(row, col, physical_rows - 1, 200.0f);
            }
        }
    }
    round_to_bf16(logits_f);
    std::vector<std::uint16_t> bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { bits[i] = f32_to_bf16(logits_f[i]); }

    DeviceBuffer d_targets =
        to_device(std::vector<std::int32_t>(static_cast<std::size_t>(kWidth) * kBatch, 0));
    DeviceBuffer d_logits = to_device(bits);
    DeviceBuffer d_ids    = to_device(ids_batch);
    DeviceBuffer d_parent = to_device(parent_batch);
    DeviceBuffer d_valid  = to_device<std::int32_t>({kWidth, kWidth});
    DeviceBuffer d_extent = to_device<std::int32_t>({7, 7});

    GuardedDeviceBuffer d_counts0(static_cast<std::size_t>(token_domain) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_counts1(static_cast<std::size_t>(token_domain) * sizeof(std::int32_t));
    d_counts0.fill(0);
    d_counts1.fill(0);
    ops::SamplingConfig cfg{};
    cfg.temperature = 2.0f;
    cfg.p_less      = 1;
    cfg.seed        = 0x123456789abcdef0ull;
    std::vector<ops::SamplingConfig> configs{cfg, cfg};
    configs[0].token_counts = static_cast<std::int32_t*>(d_counts0.data());
    configs[1].token_counts = static_cast<std::int32_t*>(d_counts1.data());
    DeviceBuffer d_configs  = to_device(configs);

    GuardedDeviceBuffer d_length(kBatch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_anchors(kBatch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_licensed(static_cast<std::size_t>(kWidth) * kBatch *
                                   sizeof(std::int32_t));
    GuardedDeviceBuffer d_lic_count(kBatch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(kBatch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_column(kBatch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_path(static_cast<std::size_t>(kWidth) * kBatch * sizeof(std::int32_t));
    initialize(d_length, std::vector<std::int32_t>{40, 80});
    initialize(d_anchors, std::vector<std::int32_t>{-1, -1});
    d_licensed.fill(0x9d);
    initialize(d_lic_count, std::vector<std::int32_t>{-1, -1});
    initialize(d_accepted, std::vector<std::int32_t>{-1, -1});
    initialize(d_column, std::vector<std::int32_t>{-1, -1});
    d_path.fill(0x9d);

    Tensor target_t(d_targets.p, DType::I32, {kWidth, kBatch});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, kWidth, kBatch});
    Tensor ids_t(d_ids.p, DType::I32, {kWidth, kBatch});
    Tensor parent_t(d_parent.p, DType::I32, {kWidth, kBatch});
    Tensor valid_t(d_valid.p, DType::I32, {kBatch});
    Tensor extent_t(d_extent.p, DType::I32, {kBatch});
    Tensor length_t(d_length.data(), DType::I32, {kBatch});
    Tensor anchors_t(d_anchors.data(), DType::I32, {kBatch});
    Tensor licensed_t(d_licensed.data(), DType::I32, {kWidth, kBatch});
    Tensor lic_count_t(d_lic_count.data(), DType::I32, {kBatch});
    Tensor accepted_t(d_accepted.data(), DType::I32, {kBatch});
    Tensor column_t(d_column.data(), DType::I32, {kBatch});
    Tensor path_t(d_path.data(), DType::I32, {kWidth, kBatch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(token_domain, kWidth, kWidth,
                                                                     kBatch, kBatch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_tree_drafts(
        target_t, logits_t, ids_t, parent_t, valid_t, extent_t, length_t, anchors_t, licensed_t,
        lic_count_t, accepted_t, column_t, path_t, token_domain,
        static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();

    std::vector<std::int32_t> want_lic(static_cast<std::size_t>(kWidth) * kBatch, 0);
    want_lic[0]                                    = peak0[0];
    want_lic[1]                                    = peak0[1];
    want_lic[2]                                    = peak0[2];
    want_lic[static_cast<std::size_t>(kWidth)]     = peak1[0];
    want_lic[static_cast<std::size_t>(kWidth) + 1] = peak1[1];
    want_lic[static_cast<std::size_t>(kWidth) + 2] = peak1[2];
    std::vector<std::int32_t> want_path(static_cast<std::size_t>(kWidth) * kBatch, 0);
    want_path[0]                                    = 0;
    want_path[1]                                    = 2;
    want_path[2]                                    = 6;
    want_path[static_cast<std::size_t>(kWidth)]     = 0;
    want_path[static_cast<std::size_t>(kWidth) + 1] = 2;
    want_path[static_cast<std::size_t>(kWidth) + 2] = 6;

    int failures = verify_exact(
        (std::string(label) + " licensed").c_str(),
        read<std::int32_t>(d_licensed, static_cast<std::size_t>(kWidth) * kBatch), want_lic);
    failures += verify_exact((std::string(label) + " path").c_str(),
                             read<std::int32_t>(d_path, static_cast<std::size_t>(kWidth) * kBatch),
                             want_path);
    failures += verify_exact((std::string(label) + " accepted").c_str(),
                             read<std::int32_t>(d_accepted, kBatch), {2, 2});
    failures += verify_exact((std::string(label) + " licensed count").c_str(),
                             read<std::int32_t>(d_lic_count, kBatch), {3, 3});
    failures += verify_exact((std::string(label) + " column").c_str(),
                             read<std::int32_t>(d_column, kBatch), {6, 6});
    failures += verify_exact((std::string(label) + " anchors").c_str(),
                             read<std::int32_t>(d_anchors, kBatch), {peak0[2], peak1[2]});
    failures += verify_exact((std::string(label) + " lengths").c_str(),
                             read<std::int32_t>(d_length, kBatch), {43, 83});
    failures += d_licensed.verify_guards((std::string(label) + " licensed guards").c_str());
    failures += d_path.verify_guards((std::string(label) + " path guards").c_str());
    failures += d_counts0.verify_guards((std::string(label) + " counts0 guards").c_str());
    failures += d_counts1.verify_guards((std::string(label) + " counts1 guards").c_str());
    if (workspace.used() != 0 || workspace.peak_used() != workspace_bytes) {
        std::cerr << label << ": workspace query/execution high-water mismatch\n";
        ++failures;
    }
    return failures;
}

// Same B=2 layout as the peaked walk, but T=2 p-less support is two in-domain
// tokens per row (the live coding sampler). A compact-row mass-finalize race
// would leak the other row's survivors into licensed_tokens.
int p_less_tree_batch_flat_support_isolation_case(int physical_rows, int token_domain,
                                                  unsigned long long seeds, const char* label) {
    constexpr int kWidth = 4;
    constexpr int kBatch = 2;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> ids0{7, 10, 11, 12};
    const std::vector<std::int32_t> ids1{8, 20, 21, 22};
    const int row0_a = 10;
    const int row0_b = 11;
    const int row1_a = 20;
    const int row1_b = 21;
    std::vector<std::int32_t> parent_batch;
    std::vector<std::int32_t> ids_batch;
    parent_batch.insert(parent_batch.end(), parent.begin(), parent.end());
    parent_batch.insert(parent_batch.end(), parent.begin(), parent.end());
    ids_batch.insert(ids_batch.end(), ids0.begin(), ids0.end());
    ids_batch.insert(ids_batch.end(), ids1.begin(), ids1.end());

    std::vector<float> logits_f(static_cast<std::size_t>(physical_rows) * kWidth * kBatch, -20.0f);
    const auto plant = [&](int row, int col, int token) {
        const std::size_t base =
            (static_cast<std::size_t>(row) * kWidth + static_cast<std::size_t>(col)) *
            static_cast<std::size_t>(physical_rows);
        logits_f[base + static_cast<std::size_t>(token)] = 20.0f;
    };
    for (int col = 0; col < kWidth; ++col) {
        plant(0, col, row0_a);
        plant(0, col, row0_b);
        plant(1, col, row1_a);
        plant(1, col, row1_b);
        if (physical_rows > token_domain) {
            const std::size_t b0 =
                static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
            const std::size_t b1 =
                (static_cast<std::size_t>(kWidth) + static_cast<std::size_t>(col)) *
                static_cast<std::size_t>(physical_rows);
            logits_f[b0 + static_cast<std::size_t>(token_domain)]      = 100.0f;
            logits_f[b0 + static_cast<std::size_t>(physical_rows - 1)] = 200.0f;
            logits_f[b1 + static_cast<std::size_t>(token_domain)]      = 100.0f;
            logits_f[b1 + static_cast<std::size_t>(physical_rows - 1)] = 200.0f;
        }
    }
    round_to_bf16(logits_f);
    std::vector<std::uint16_t> bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { bits[i] = f32_to_bf16(logits_f[i]); }

    DeviceBuffer d_targets =
        to_device(std::vector<std::int32_t>(static_cast<std::size_t>(kWidth) * kBatch, 0));
    DeviceBuffer d_logits  = to_device(bits);
    DeviceBuffer d_ids     = to_device(ids_batch);
    DeviceBuffer d_parent  = to_device(parent_batch);
    DeviceBuffer d_valid   = to_device<std::int32_t>({kWidth, kWidth});
    DeviceBuffer d_extent  = to_device<std::int32_t>({1, 1});
    DeviceBuffer d_length  = to_device<std::int32_t>({40, 80});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1, -1});
    DeviceBuffer d_licensed(static_cast<std::size_t>(kWidth) * kBatch * sizeof(std::int32_t));
    DeviceBuffer d_lic_count(kBatch * sizeof(std::int32_t));
    DeviceBuffer d_accepted(kBatch * sizeof(std::int32_t));
    DeviceBuffer d_column(kBatch * sizeof(std::int32_t));
    DeviceBuffer d_path(static_cast<std::size_t>(kWidth) * kBatch * sizeof(std::int32_t));
    DeviceBuffer d_counts0 =
        to_device(std::vector<std::int32_t>(static_cast<std::size_t>(token_domain), 0));
    DeviceBuffer d_counts1 =
        to_device(std::vector<std::int32_t>(static_cast<std::size_t>(token_domain), 0));

    Tensor target_t(d_targets.p, DType::I32, {kWidth, kBatch});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, kWidth, kBatch});
    Tensor ids_t(d_ids.p, DType::I32, {kWidth, kBatch});
    Tensor parent_t(d_parent.p, DType::I32, {kWidth, kBatch});
    Tensor valid_t(d_valid.p, DType::I32, {kBatch});
    Tensor extent_t(d_extent.p, DType::I32, {kBatch});
    Tensor length_t(d_length.p, DType::I32, {kBatch});
    Tensor anchors_t(d_anchors.p, DType::I32, {kBatch});
    Tensor licensed_t(d_licensed.p, DType::I32, {kWidth, kBatch});
    Tensor lic_count_t(d_lic_count.p, DType::I32, {kBatch});
    Tensor accepted_t(d_accepted.p, DType::I32, {kBatch});
    Tensor column_t(d_column.p, DType::I32, {kBatch});
    Tensor path_t(d_path.p, DType::I32, {kWidth, kBatch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(token_domain, kWidth, kWidth,
                                                                     kBatch, kBatch);
    int failures = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        ops::SamplingConfig cfg{};
        cfg.temperature = 2.0f;
        cfg.p_less      = 1;
        cfg.seed        = seed;
        std::vector<ops::SamplingConfig> configs{cfg, cfg};
        configs[0].token_counts = static_cast<std::int32_t*>(d_counts0.p);
        configs[1].token_counts = static_cast<std::int32_t*>(d_counts1.p);
        DeviceBuffer d_configs  = to_device(configs);
        WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
        ops::speculative_accept_tree_drafts(
            target_t, logits_t, ids_t, parent_t, valid_t, extent_t, length_t, anchors_t, licensed_t,
            lic_count_t, accepted_t, column_t, path_t, token_domain,
            static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
        cuda_synchronize();
        const auto licensed =
            from_device<std::int32_t>(d_licensed, static_cast<std::size_t>(kWidth) * kBatch);
        const auto counts = from_device<std::int32_t>(d_lic_count, kBatch);
        for (int row = 0; row < kBatch; ++row) {
            const int n = counts[static_cast<std::size_t>(row)];
            if (n < 1 || n > kWidth) {
                std::cerr << label << " seed=" << seed << " row=" << row << " licensed_count=" << n
                          << '\n';
                ++failures;
                continue;
            }
            for (int i = 0; i < n; ++i) {
                const int tok =
                    licensed[static_cast<std::size_t>(row) * kWidth + static_cast<std::size_t>(i)];
                const bool ok0 = tok == row0_a || tok == row0_b;
                const bool ok1 = tok == row1_a || tok == row1_b;
                if (row == 0 && !ok0) {
                    std::cerr << label << " seed=" << seed << " row 0 licensed " << tok
                              << " is outside {10,11}\n";
                    ++failures;
                }
                if (row == 1 && !ok1) {
                    std::cerr << label << " seed=" << seed << " row 1 licensed " << tok
                              << " is outside {20,21}\n";
                    ++failures;
                }
            }
        }
    }
    return failures;
}

// B rows of three drafts, each with its own tokens and accepted length (all of 0..3 from four rows
// on). Every column's target distribution is one token, so sampling has a single outcome: the
// accepted drafts, then the column's token. A row that read another row's logits, workspace or
// operands would publish tokens outside its own eight ids.
int batched_sampling_workspace_stride_case(int vocabulary, int batch, bool p_less) {
    constexpr int k         = 3;
    constexpr int columns   = k + 1;
    const int physical_rows = vocabulary;
    const int token_domain  = vocabulary;
    const std::string label = "speculative sampling V=" + std::to_string(vocabulary) +
                              " B=" + std::to_string(batch) + (p_less ? " p-less" : "");

    std::vector<std::int32_t> drafts;
    std::vector<std::int32_t> winners;
    std::vector<std::int32_t> initial_lengths;
    std::vector<std::int32_t> want_licensed;
    std::vector<std::int32_t> want_counts;
    std::vector<std::int32_t> want_accepted;
    std::vector<std::int32_t> want_lengths;
    std::vector<std::int32_t> want_anchors;
    for (int row = 0; row < batch; ++row) {
        const int length = (1 + 2 * row + row / 2) % columns; // accepted drafts
        const int first  = 8 * row;
        for (int j = 0; j < k; ++j) { drafts.push_back(first + j); }
        for (int col = 0; col < columns; ++col) {
            const int token = col < length ? first + col : first + 4 + col;
            winners.push_back(token);
            want_licensed.push_back(col <= length ? token : 0);
        }
        initial_lengths.push_back(100 * (row + 1));
        want_counts.push_back(length + 1);
        want_accepted.push_back(length);
        want_lengths.push_back(100 * (row + 1) + length + 1);
        want_anchors.push_back(first + 4 + length);
    }
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns * batch,
                                      f32_to_bf16(-20.0f));
    for (int row = 0; row < batch; ++row) {
        for (int col = 0; col < columns; ++col) {
            const std::size_t base =
                (static_cast<std::size_t>(row) * columns + col) * physical_rows;
            logits[base + static_cast<std::size_t>(winners[row * columns + col])] =
                f32_to_bf16(20.0f);
        }
    }

    DeviceBuffer d_targets = to_device(winners);
    DeviceBuffer d_logits  = to_device(logits);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device(std::vector<std::int32_t>(batch, k));
    DeviceBuffer d_lengths = to_device(initial_lengths);
    DeviceBuffer d_anchors = to_device(std::vector<std::int32_t>(batch, -1));
    DeviceBuffer d_licensed(static_cast<std::size_t>(columns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));

    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    if (p_less) {
        config.p_less = 1;
    } else {
        config.top_k = 1;
    }
    const std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch), config);
    DeviceBuffer d_configs = to_device(configs);

    Tensor targets(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_tensor(d_logits.p, DType::BF16, {physical_rows, columns, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {columns, batch});
    Tensor counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch,
                                                                       batch);
    WorkspaceArena workspace(workspace_bytes);
    ops::speculative_accept_greedy_drafts(
        targets, logits_tensor, draft_tensor, extents, lengths, anchors, licensed, counts, accepted,
        token_domain, static_cast<const ops::SamplingConfig*>(d_configs.p), workspace, nullptr);
    cuda_synchronize();

    int failures = verify_exact(
        (label + " licensed").c_str(),
        from_device<std::int32_t>(d_licensed, static_cast<std::size_t>(columns) * batch),
        want_licensed);
    failures += verify_exact((label + " counts").c_str(),
                             from_device<std::int32_t>(d_counts, batch), want_counts);
    failures += verify_exact((label + " accepted").c_str(),
                             from_device<std::int32_t>(d_accepted, batch), want_accepted);
    failures += verify_exact((label + " lengths").c_str(),
                             from_device<std::int32_t>(d_lengths, batch), want_lengths);
    failures += verify_exact((label + " anchors").c_str(),
                             from_device<std::int32_t>(d_anchors, batch), want_anchors);
    return failures;
}

std::pair<std::vector<std::int32_t>, std::vector<float>>
make_chain_selector(const std::vector<std::int32_t>& drafts, float q_draft, int cap = 16) {
    const int k = static_cast<int>(drafts.size());
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * static_cast<std::size_t>(k));
    std::vector<float> q(static_cast<std::size_t>(cap) * static_cast<std::size_t>(k), 0.0f);
    for (int i = 0; i < k; ++i) {
        const std::size_t base = static_cast<std::size_t>(cap) * i;
        ids[base]              = drafts[static_cast<std::size_t>(i)];
        q[base]                = q_draft;
        for (int c = 1; c < cap; ++c) {
            ids[base + static_cast<std::size_t>(c)] = 2000 + c + 32 * i;
        }
    }
    return {ids, q};
}

int greedy_ignores_selector_case() {
    constexpr int k            = 5;
    constexpr int accepted     = 2;
    constexpr int token_domain = 64;
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k));
    for (int i = 0; i <= k; ++i) {
        targets[static_cast<std::size_t>(i)] = 3 + 2 * i;
        if (i < k) { drafts[static_cast<std::size_t>(i)] = targets[static_cast<std::size_t>(i)]; }
    }
    drafts[static_cast<std::size_t>(accepted)] = targets[static_cast<std::size_t>(accepted)] + 1;
    const std::int32_t initial_length          = 200 + k;
    const auto expected                        = accept_state_oracle(
        drafts, accepted, targets[static_cast<std::size_t>(accepted)], initial_length);
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(token_domain) * (k + 1));
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<std::uint16_t>(0x3f00u + (i % 127u));
    }
    std::vector<std::int32_t> token_counts(token_domain);
    for (int i = 0; i < token_domain; ++i) { token_counts[static_cast<std::size_t>(i)] = i % 5; }
    const auto [ids, q] = make_chain_selector(drafts, 0.0f);
    return execute_accept_case("speculative greedy ignores selector q", targets, logits,
                               token_domain, drafts, initial_length, token_domain,
                               ops::SamplingConfig{}, token_counts, expected, &ids, &q);
}

int onehot_selector_matches_null_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 5;
    constexpr int accepted      = 2;
    const std::vector<std::int32_t> drafts{17, 7919, 65537, 131071, 200003};
    std::vector<std::int32_t> targets(static_cast<std::size_t>(k + 1));
    for (int i = 0; i <= k; ++i) { targets[static_cast<std::size_t>(i)] = 101 + i; }
    constexpr std::int32_t correction = 150001;

    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        const int winner =
            col < accepted ? drafts[static_cast<std::size_t>(col)] : correction + col - accepted;
        logits[base + static_cast<std::size_t>(winner)] = 20.0f;
        logits[base + token_domain]                     = 100.0f;
        logits[base + physical_rows - 1]                = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    const std::int32_t initial_length = 4093;
    const auto expected = accept_state_oracle(drafts, accepted, correction, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    token_counts[static_cast<std::size_t>(drafts[0])]  = 3;
    token_counts[static_cast<std::size_t>(drafts[1])]  = 5;
    token_counts[static_cast<std::size_t>(correction)] = 7;

    ops::SamplingConfig config{};
    config.temperature  = 1.0f;
    config.top_k        = 1;
    config.top_p        = 0.9f;
    config.min_p        = 0.5f;
    config.seed         = 0x123456789abcdef0ull;
    const auto [ids, q] = make_chain_selector(drafts, 1.0f);
    return execute_accept_case("speculative sampling one-hot selector q", targets, logits_bits,
                               physical_rows, drafts, initial_length, token_domain, config,
                               token_counts, expected, &ids, &q);
}

int zero_q_rejects_and_corrects_case(int token_domain) {
    constexpr int k = 1;
    const std::vector<std::int32_t> drafts{7};
    const std::vector<std::int32_t> targets{3, 11};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[3]                                           = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 11] = 20.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }
    const std::int32_t initial_length = 40;
    const auto expected               = accept_state_oracle(drafts, 0, 3, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature  = 1.0f;
    config.top_k        = 1;
    config.seed         = 1ull;
    const auto [ids, q] = make_chain_selector(drafts, 0.0f);
    return execute_accept_case("speculative sampling q(d)=0 rejects and corrects V=" +
                                   std::to_string(token_domain),
                               targets, logits_bits, token_domain, drafts, initial_length,
                               token_domain, config, token_counts, expected, &ids, &q);
}

int fractional_q_accepts_when_p_covers_q() {
    constexpr int token_domain = 64;
    constexpr int k            = 1;
    const std::vector<std::int32_t> drafts{7};
    const std::vector<std::int32_t> targets{7, 11};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[7]                                           = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 11] = 20.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }
    const std::int32_t initial_length = 40;
    const auto expected               = accept_state_oracle(drafts, 1, 11, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature  = 1.0f;
    config.top_k        = 1;
    config.seed         = 7ull;
    const auto [ids, q] = make_chain_selector(drafts, 0.5f);
    return execute_accept_case("speculative sampling q=0.5 p=1 accepts", targets, logits_bits,
                               token_domain, drafts, initial_length, token_domain, config,
                               token_counts, expected, &ids, &q);
}

int fractional_q_rejects_when_p_is_zero() {
    constexpr int token_domain = 64;
    constexpr int k            = 1;
    const std::vector<std::int32_t> drafts{7};
    const std::vector<std::int32_t> targets{3, 11};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[3]                                           = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 11] = 20.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }
    const std::int32_t initial_length = 40;
    const auto expected               = accept_state_oracle(drafts, 0, 3, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature  = 1.0f;
    config.top_k        = 1;
    config.seed         = 7ull;
    const auto [ids, q] = make_chain_selector(drafts, 0.5f);
    return execute_accept_case("speculative sampling q=0.5 p=0 rejects", targets, logits_bits,
                               token_domain, drafts, initial_length, token_domain, config,
                               token_counts, expected, &ids, &q);
}

int residual_p_minus_q_prefers_uncovered_mass() {
    constexpr int token_domain = 64;
    constexpr int k            = 1;
    const std::vector<std::int32_t> drafts{7};
    const std::vector<std::int32_t> targets{3, 11};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * (k + 1), -20.0f);
    logits[3]                                           = 20.0f;
    logits[11]                                          = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 11] = 20.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }
    const std::int32_t initial_length = 40;
    const auto expected               = accept_state_oracle(drafts, 0, 11, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature = 1.0f;
    config.top_k       = 3;
    config.seed        = 7ull;
    constexpr int cap  = 16;
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * k, 0);
    std::vector<float> q(static_cast<std::size_t>(cap) * k, 0.0f);
    ids[0] = 7;
    q[0]   = 0.5f;
    ids[1] = 3;
    q[1]   = 0.5f;
    ids[2] = 11;
    q[2]   = 0.0f;
    return execute_accept_case("speculative sampling residual p-q picks uncovered token", targets,
                               logits_bits, token_domain, drafts, initial_length, token_domain,
                               config, token_counts, expected, &ids, &q);
}

int p_less_fractional_q_residual_does_not_reemit_draft(int physical_rows, int token_domain,
                                                       int uncovered, const char* label) {
    // Adaptive DFlash chain writes a 16-way q. P-less V={draft, uncovered} with q(draft)
    // covering the draft's p' must reject and sample the uncovered residual token — never
    // fall back to the rejected draft (that loop is the observed punctuation collapse).
    constexpr int k     = 1;
    constexpr int draft = 7;
    const std::vector<std::int32_t> drafts{draft};
    const std::vector<std::int32_t> targets{3, 11};
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    logits[draft]                                               = 20.0f;
    logits[uncovered]                                           = 20.0f;
    logits[static_cast<std::size_t>(physical_rows) + uncovered] = 20.0f;
    if (physical_rows > token_domain) {
        logits[token_domain]                                                = 100.0f;
        logits[physical_rows - 1]                                           = 200.0f;
        logits[static_cast<std::size_t>(physical_rows) + token_domain]      = 100.0f;
        logits[static_cast<std::size_t>(physical_rows) + physical_rows - 1] = 200.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    constexpr std::int32_t initial_length = 40;
    const auto expected = accept_state_oracle(drafts, 0, uncovered, initial_length);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    ops::SamplingConfig config{};
    config.temperature = 2.0f;
    config.p_less      = 1;
    // Block verification's hop-1 uniform: h_1 = p_1 = min(p'(draft)/q(draft), 1) = 0.625.
    config.seed = seed_with_uniform_in(initial_length + 1,
                                       ops::kSamplePurposeSpeculativeBlockAccept, 1u, 0.625f, 1.0f);
    constexpr int cap = 16;
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * k, 0);
    std::vector<float> q(static_cast<std::size_t>(cap) * k, 0.0f);
    ids[0] = draft;
    q[0]   = 0.8f;
    ids[1] = 2001;
    q[1]   = 0.2f;
    return execute_accept_case(label, targets, logits_bits, physical_rows, drafts, initial_length,
                               token_domain, config, token_counts, expected, &ids, &q);
}

bool p_less_token_suppressed(const ops::SamplingConfig& config, int token) {
    const int count =
        std::min(config.suppressed_token_count, ops::SamplingConfig::kMaximumSuppressedTokens);
    for (int i = 0; i < count; ++i) {
        if (config.suppressed_tokens[i] == token) { return true; }
    }
    return false;
}

std::vector<int> p_less_support_oracle(const std::vector<float>& logits, int physical_rows, int col,
                                       int token_domain, const ops::SamplingConfig& config) {
    const std::size_t base =
        static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
    double max_scaled = 0.0;
    bool have_max     = false;
    for (int token = 0; token < token_domain; ++token) {
        if (p_less_token_suppressed(config, token)) { continue; }
        const double scaled = static_cast<double>(logits[base + static_cast<std::size_t>(token)]) /
                              config.temperature;
        if (!have_max || scaled > max_scaled) {
            max_scaled = scaled;
            have_max   = true;
        }
    }
    std::vector<double> weights(static_cast<std::size_t>(token_domain), 0.0);
    double total = 0.0;
    for (int token = 0; token < token_domain; ++token) {
        if (p_less_token_suppressed(config, token)) { continue; }
        const double w =
            std::exp(static_cast<double>(logits[base + static_cast<std::size_t>(token)]) /
                         config.temperature -
                     max_scaled);
        weights[static_cast<std::size_t>(token)] = w;
        total += w;
    }
    double collision = 0.0;
    for (int token = 0; token < token_domain; ++token) {
        if (p_less_token_suppressed(config, token) || !(total > 0.0)) { continue; }
        const double p = weights[static_cast<std::size_t>(token)] / total;
        collision += p * p;
    }
    // Independent public formula (epsilon=1/16, maximum effective support=1024).
    const double cut = std::max(collision * std::exp(-0.125 / config.temperature), 1.0 / 1024.0);
    std::vector<int> support;
    for (int token = 0; token < token_domain; ++token) {
        if (p_less_token_suppressed(config, token) || !(total > 0.0)) { continue; }
        const double p = weights[static_cast<std::size_t>(token)] / total;
        if (p >= cut) { support.push_back(token); }
    }
    if (support.empty()) {
        int argmax  = -1;
        double best = 0.0;
        bool have   = false;
        for (int token = 0; token < token_domain; ++token) {
            if (p_less_token_suppressed(config, token)) { continue; }
            const double x = static_cast<double>(logits[base + static_cast<std::size_t>(token)]);
            if (!have || x > best || (x == best && token < argmax)) {
                best   = x;
                argmax = token;
                have   = true;
            }
        }
        if (argmax >= 0) { support.push_back(argmax); }
    }
    if (config.typical_exclude >= 0) {
        const auto found = std::find(support.begin(), support.end(), config.typical_exclude);
        if (found != support.end()) {
            if (support.size() == 1) {
                const int mode = support[0];
                int runner     = -1;
                float best     = 0.0f;
                bool have      = false;
                for (int token = 0; token < token_domain; ++token) {
                    if (p_less_token_suppressed(config, token) || token == mode) { continue; }
                    const float x = logits[base + static_cast<std::size_t>(token)];
                    if (!have || x > best || (x == best && token < runner)) {
                        best   = x;
                        runner = token;
                        have   = true;
                    }
                }
                if (runner >= 0) { support = {runner}; }
            } else {
                support.erase(found);
            }
        }
    }
    return support;
}

// Exactness of speculative sampling with sampled (non-greedy) drafts under p-less: draw the
// draft from a fixed non-uniform 16-way q, run the accept kernel, and compare the committed
// first token's distribution with the independent p-less oracle p' (chi-square over the support,
// plus zero mass outside it). Holds for any q; greedy drafts are the one-hot special case.
int p_less_sampled_draft_preserves_target_distribution(int physical_rows, int token_domain,
                                                       float draft_temperature_tag) {
    constexpr int active = 64; // tokens with live logits; the rest sit far below p-less
    constexpr int k      = 1;
    constexpr int cap    = 16;
    constexpr int trials = 40000;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int t = 0; t < active; ++t) {
        const float v =
            2.5f * std::sin(0.7f * static_cast<float>(t)) + 0.04f * static_cast<float>(t);
        logits[static_cast<std::size_t>(t)]                                           = v;
        logits[static_cast<std::size_t>(physical_rows) + static_cast<std::size_t>(t)] = v;
    }
    // Padding rows past the public domain must never be sampled.
    for (int t = token_domain; t < physical_rows; ++t) {
        logits[static_cast<std::size_t>(t)]                                           = 100.0f;
        logits[static_cast<std::size_t>(physical_rows) + static_cast<std::size_t>(t)] = 100.0f;
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    ops::SamplingConfig config{};
    config.temperature = 1.5f;
    config.p_less      = 1;
    const std::vector<int> support =
        p_less_support_oracle(logits, physical_rows, 0, token_domain, config);
    std::vector<double> target(token_domain, 0.0);
    {
        double max_scaled = -1e30;
        for (int t = 0; t < token_domain; ++t) {
            max_scaled = std::max(max_scaled,
                                  static_cast<double>(logits[static_cast<std::size_t>(t)]) / 1.5);
        }
        double z = 0.0;
        for (const int t : support) {
            z += std::exp(logits[static_cast<std::size_t>(t)] / 1.5 - max_scaled);
        }
        for (const int t : support) {
            target[static_cast<std::size_t>(t)] =
                std::exp(logits[static_cast<std::size_t>(t)] / 1.5 - max_scaled) / z;
        }
    }

    // q: 16 candidates, softmax at a different temperature over a shifted pattern, so it
    // overlaps the support only partly and puts mass on tokens outside it.
    std::vector<std::int32_t> ids(cap);
    std::vector<float> q(cap);
    double qsum = 0.0;
    for (int c = 0; c < cap; ++c) {
        ids[static_cast<std::size_t>(c)] = (c * 5 + 3) % active;
        const double w =
            std::exp(logits[static_cast<std::size_t>(ids[static_cast<std::size_t>(c)])] /
                         (1.0 + draft_temperature_tag) +
                     0.3 * std::cos(static_cast<double>(c)));
        q[static_cast<std::size_t>(c)] = static_cast<float>(w);
        qsum += w;
    }
    for (float& value : q) { value = static_cast<float>(value / qsum); }

    std::vector<std::int32_t> counts_init(token_domain, 0);
    DeviceBuffer d_targets = to_device(std::vector<std::int32_t>{0, 0});
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_drafts  = to_device(std::vector<std::int32_t>{0});
    DeviceBuffer d_counts  = to_device(counts_init);
    DeviceBuffer d_extent  = to_device<std::int32_t>({k});
    DeviceBuffer d_sel_ids = to_device(ids);
    DeviceBuffer d_sel_q   = to_device(q);
    config.token_counts    = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config  = device_config(config);
    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    Tensor sel_ids_t(d_sel_ids.p, DType::I32, {cap, k});
    Tensor sel_q_t(d_sel_q.p, DType::FP32, {cap, k});
    WorkspaceArena workspace(std::max<std::size_t>(
        256,
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1)));

    std::mt19937_64 rng(0x5eedULL);
    std::discrete_distribution<int> draw(q.begin(), q.end());
    std::vector<std::int64_t> observed(token_domain, 0);
    int accepted_total = 0;
    for (int trial = 0; trial < trials; ++trial) {
        const std::int32_t draft = ids[static_cast<std::size_t>(draw(rng))];
        cuda_check(cudaMemcpy(d_drafts.p, &draft, sizeof(draft), cudaMemcpyHostToDevice), "draft");
        config.seed = 0x9e3779b97f4a7c15ULL * static_cast<unsigned long long>(trial + 1);
        cuda_check(cudaMemcpy(d_config.p, &config, sizeof(config), cudaMemcpyHostToDevice),
                   "config");
        initialize(d_length, std::vector<std::int32_t>{40});
        workspace.reset();
        ops::speculative_accept_greedy_drafts(targets, logits_t, draft_tensor, extent, length,
                                              token, sampled, num_sampled, accepted, token_domain,
                                              static_cast<const ops::SamplingConfig*>(d_config.p),
                                              workspace, nullptr, &sel_ids_t, &sel_q_t);
        const auto first = read<std::int32_t>(d_sampled, 1);
        const auto acc   = read<std::int32_t>(d_accepted, 1);
        accepted_total += acc[0];
        if (first[0] < 0 || first[0] >= token_domain) {
            std::cerr << "p-less sampled draft: committed token out of range\n";
            return 1;
        }
        ++observed[static_cast<std::size_t>(first[0])];
    }
    double chi2 = 0.0;
    int outside = 0;
    for (int t = 0; t < token_domain; ++t) {
        const double expected = target[static_cast<std::size_t>(t)] * trials;
        if (expected <= 0.0) {
            outside += observed[static_cast<std::size_t>(t)] != 0;
            continue;
        }
        const double diff = static_cast<double>(observed[static_cast<std::size_t>(t)]) - expected;
        chi2 += diff * diff / expected;
    }
    const double dof   = std::max(1.0, static_cast<double>(support.size()) - 1.0);
    const double limit = dof + 6.0 * std::sqrt(2.0 * dof);
    // Distribution exactness holds for any q, even one treated as one-hot. The acceptance rate
    // separates the contracts: sum_d min(p'(d), q(d)) when the accept path uses the real q,
    // sum_d q(d) p'(d) when it treats the draft as a point mass.
    double expected_acceptance = 0.0;
    for (int c = 0; c < cap; ++c) {
        expected_acceptance +=
            std::min(target[static_cast<std::size_t>(ids[static_cast<std::size_t>(c)])],
                     static_cast<double>(q[static_cast<std::size_t>(c)]));
    }
    const double acceptance = static_cast<double>(accepted_total) / trials;
    const double acceptance_tolerance =
        6.0 * std::sqrt(expected_acceptance * (1.0 - expected_acceptance) / trials) + 1e-3;
    std::cout << "p-less sampled draft V=" << token_domain << ": support=" << support.size()
              << " chi2=" << chi2 << " (limit " << limit << ") acceptance=" << acceptance
              << " (expected " << expected_acceptance << ") outside=" << outside << "\n";
    if (outside == 0 && chi2 < limit &&
        std::abs(acceptance - expected_acceptance) < acceptance_tolerance) {
        return 0;
    }
    std::cerr
        << "p-less speculative sampling with a sampled draft changed the target distribution\n";
    return 1;
}

// Block verification exactness over a two-draft chain. Drafts come from two different 16-way q
// that leave real target mass uncovered. The first two emitted tokens (the second drawn from the
// oracle when a round emits one) must follow p'_0 x p'_1, and the mean and second moment of the
// accepted length must match an independent enumeration of Algorithm 2 over every draft pair.
// `chained` gives every column the same law and runs two rounds per trial with one seed, the
// second starting where the first ended: its accepted length must also match, which fails if a
// round reuses a uniform the previous round's acceptance conditioned on.
int p_less_block_verification_case(int physical_rows, int token_domain, bool chained) {
    constexpr int active        = 64;
    constexpr int k             = 2;
    constexpr int cap           = 16;
    constexpr int trials        = 60000;
    constexpr float temperature = 1.5f;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * (k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const float shift = chained ? 0.0f : 0.13f * static_cast<float>(col);
        for (int t = 0; t < active; ++t) {
            logits[static_cast<std::size_t>(col) * physical_rows + static_cast<std::size_t>(t)] =
                2.5f * std::sin((0.7f + shift) * static_cast<float>(t)) +
                0.04f * static_cast<float>(t);
        }
        for (int t = token_domain; t < physical_rows; ++t) {
            logits[static_cast<std::size_t>(col) * physical_rows + static_cast<std::size_t>(t)] =
                100.0f;
        }
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    ops::SamplingConfig config{};
    config.temperature = temperature;
    config.p_less      = 1;
    std::vector<std::vector<double>> target(k + 1, std::vector<double>(token_domain, 0.0));
    std::vector<std::vector<int>> support(k + 1);
    for (int col = 0; col <= k; ++col) {
        support[col] = p_less_support_oracle(logits, physical_rows, col, token_domain, config);
        const std::size_t base = static_cast<std::size_t>(col) * physical_rows;
        double max_scaled      = -1e30;
        for (const int t : support[col]) {
            max_scaled = std::max(max_scaled, static_cast<double>(logits[base + t]) / temperature);
        }
        double z = 0.0;
        for (const int t : support[col]) {
            z += std::exp(logits[base + t] / temperature - max_scaled);
        }
        for (const int t : support[col]) {
            target[col][static_cast<std::size_t>(t)] =
                std::exp(logits[base + t] / temperature - max_scaled) / z;
        }
    }

    // Hop-major selector layout [cap, k]: hop h owns entries [h*cap, (h+1)*cap). Distinct ids.
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * k);
    std::vector<float> q(static_cast<std::size_t>(cap) * k);
    for (int h = 0; h < k; ++h) {
        double qsum = 0.0;
        for (int c = 0; c < cap; ++c) {
            const int token                            = (c * (5 + 2 * h) + 3 + h) % active;
            ids[static_cast<std::size_t>(h) * cap + c] = token;
            const double w =
                std::exp(logits[static_cast<std::size_t>(h) * physical_rows + token] / 0.8 +
                         0.3 * std::cos(static_cast<double>(c + h)));
            q[static_cast<std::size_t>(h) * cap + c] = static_cast<float>(w);
            qsum += w;
        }
        for (int c = 0; c < cap; ++c) {
            q[static_cast<std::size_t>(h) * cap + c] =
                static_cast<float>(q[static_cast<std::size_t>(h) * cap + c] / qsum);
        }
    }
    const auto q_at = [&](int h, int token) {
        for (int c = 0; c < cap; ++c) {
            if (ids[static_cast<std::size_t>(h) * cap + c] == token) {
                return static_cast<double>(q[static_cast<std::size_t>(h) * cap + c]);
            }
        }
        return 0.0;
    };
    double uncovered = 1.0;
    for (int c = 0; c < cap; ++c) {
        uncovered -= target[1][static_cast<std::size_t>(ids[static_cast<std::size_t>(cap) + c])];
    }

    // Independent Algorithm 2 over dense laws: E[tau] = 2 h2 + (1 - h2) h1, E[tau^2] = 4 h2 + (1 -
    // h2) h1.
    double mean_tau  = 0.0;
    double mean_tau2 = 0.0;
    for (int c0 = 0; c0 < cap; ++c0) {
        for (int c1 = 0; c1 < cap; ++c1) {
            const int d0    = ids[static_cast<std::size_t>(c0)];
            const int d1    = ids[static_cast<std::size_t>(cap) + c1];
            const double w  = static_cast<double>(q[static_cast<std::size_t>(c0)]) *
                              static_cast<double>(q[static_cast<std::size_t>(cap) + c1]);
            const double p1 = std::min(target[0][static_cast<std::size_t>(d0)] / q_at(0, d0), 1.0);
            double z1       = 0.0;
            for (int x = 0; x < token_domain; ++x) {
                z1 += std::max(p1 * target[1][static_cast<std::size_t>(x)] - q_at(1, x), 0.0);
            }
            const double denom = z1 + 1.0 - p1;
            const double h1    = denom > 0.0 ? z1 / denom : 1.0;
            const double h2 =
                std::min(p1 * target[1][static_cast<std::size_t>(d1)] / q_at(1, d1), 1.0);
            mean_tau += w * (2.0 * h2 + (1.0 - h2) * h1);
            mean_tau2 += w * (4.0 * h2 + (1.0 - h2) * h1);
        }
    }
    const double sd_tau = std::sqrt(std::max(mean_tau2 - mean_tau * mean_tau, 1e-12));

    std::vector<std::int32_t> counts_init(token_domain, 0);
    DeviceBuffer d_targets = to_device(std::vector<std::int32_t>(k + 1, 0));
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_drafts  = to_device(std::vector<std::int32_t>(k, 0));
    DeviceBuffer d_counts  = to_device(counts_init);
    DeviceBuffer d_extent  = to_device<std::int32_t>({k});
    DeviceBuffer d_sel_ids = to_device(ids);
    DeviceBuffer d_sel_q   = to_device(q);
    config.token_counts    = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config  = device_config(config);
    GuardedDeviceBuffer d_length(sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(sizeof(std::int32_t));
    GuardedDeviceBuffer d_sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(sizeof(std::int32_t));
    Tensor targets(d_targets.p, DType::I32, {k + 1});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, k + 1});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.data(), DType::I32, {1});
    Tensor token(d_token.data(), DType::I32, {1});
    Tensor sampled(d_sampled.data(), DType::I32, {k + 1});
    Tensor num_sampled(d_num.data(), DType::I32, {1});
    Tensor accepted(d_accepted.data(), DType::I32, {1});
    Tensor sel_ids_t(d_sel_ids.p, DType::I32, {cap, k});
    Tensor sel_q_t(d_sel_q.p, DType::FP32, {cap, k});
    WorkspaceArena workspace(std::max<std::size_t>(
        256,
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1)));

    std::mt19937_64 rng(chained ? 0xc4a1ULL : 0xb10cULL);
    std::discrete_distribution<int> draw0(q.begin(), q.begin() + cap);
    std::discrete_distribution<int> draw1(q.begin() + cap, q.end());
    std::discrete_distribution<int> oracle1(target[1].begin(), target[1].end());
    const auto run_round = [&](std::int32_t start, std::vector<std::int32_t>& out, int& produced,
                               int& acc) {
        const std::vector<std::int32_t> drafts{ids[static_cast<std::size_t>(draw0(rng))],
                                               ids[static_cast<std::size_t>(cap) + draw1(rng)]};
        cuda_check(cudaMemcpy(d_drafts.p, drafts.data(), drafts.size() * sizeof(std::int32_t),
                              cudaMemcpyHostToDevice),
                   "drafts");
        initialize(d_length, std::vector<std::int32_t>{start});
        workspace.reset();
        ops::speculative_accept_greedy_drafts(targets, logits_t, draft_tensor, extent, length,
                                              token, sampled, num_sampled, accepted, token_domain,
                                              static_cast<const ops::SamplingConfig*>(d_config.p),
                                              workspace, nullptr, &sel_ids_t, &sel_q_t);
        out      = read<std::int32_t>(d_sampled, k + 1);
        produced = read<std::int32_t>(d_num, 1)[0];
        acc      = read<std::int32_t>(d_accepted, 1)[0];
    };

    const auto top3 = [&](int col) {
        std::vector<int> order = support[col];
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return target[col][static_cast<std::size_t>(a)] >
                   target[col][static_cast<std::size_t>(b)];
        });
        order.resize(std::min<std::size_t>(3, order.size()));
        return order;
    };
    const std::vector<int> top0 = top3(0);
    const std::vector<int> top1 = top3(1);
    const auto bucket           = [](const std::vector<int>& top, int t) {
        const auto it = std::find(top.begin(), top.end(), t);
        return it == top.end() ? static_cast<int>(top.size()) : static_cast<int>(it - top.begin());
    };
    const int b0 = static_cast<int>(top0.size()) + 1;
    const int b1 = static_cast<int>(top1.size()) + 1;
    std::vector<std::int64_t> observed(static_cast<std::size_t>(b0 * b1), 0);
    std::vector<std::int64_t> marginal0(token_domain, 0);
    std::vector<std::int64_t> marginal1(token_domain, 0);
    double tau_sum        = 0.0;
    double second_tau_sum = 0.0;
    int outside           = 0;
    for (int trial = 0; trial < trials; ++trial) {
        config.seed = 0x9e3779b97f4a7c15ULL * static_cast<unsigned long long>(trial + 1);
        cuda_check(cudaMemcpy(d_config.p, &config, sizeof(config), cudaMemcpyHostToDevice),
                   "config");
        std::vector<std::int32_t> out;
        int produced = 0;
        int acc      = 0;
        run_round(40, out, produced, acc);
        tau_sum += acc;
        const int t0 = out[0];
        const int t1 = produced >= 2 ? out[1] : oracle1(rng);
        if (chained) {
            std::vector<std::int32_t> out2;
            int produced2 = 0;
            int acc2      = 0;
            run_round(40 + produced, out2, produced2, acc2);
            second_tau_sum += acc2;
        }
        if (t0 < 0 || t0 >= token_domain || t1 < 0 || t1 >= token_domain) {
            std::cerr << "block verification: emitted token out of range\n";
            return 1;
        }
        outside += target[0][static_cast<std::size_t>(t0)] <= 0.0;
        outside += target[1][static_cast<std::size_t>(t1)] <= 0.0;
        ++marginal0[static_cast<std::size_t>(t0)];
        ++marginal1[static_cast<std::size_t>(t1)];
        ++observed[static_cast<std::size_t>(bucket(top0, t0)) * b1 + bucket(top1, t1)];
    }
    const auto chi2_marginal = [&](const std::vector<std::int64_t>& obs, int col, double& dof) {
        double chi2 = 0.0;
        for (const int t : support[col]) {
            const double expected = target[col][static_cast<std::size_t>(t)] * trials;
            const double diff = static_cast<double>(obs[static_cast<std::size_t>(t)]) - expected;
            chi2 += diff * diff / expected;
        }
        dof = std::max(1.0, static_cast<double>(support[col].size()) - 1.0);
        return chi2;
    };
    double dof0       = 0.0;
    double dof1       = 0.0;
    const double chi0 = chi2_marginal(marginal0, 0, dof0);
    const double chi1 = chi2_marginal(marginal1, 1, dof1);
    double chij       = 0.0;
    for (int a = 0; a < b0; ++a) {
        double pa = 0.0;
        for (const int t : support[0]) {
            if (bucket(top0, t) == a) { pa += target[0][static_cast<std::size_t>(t)]; }
        }
        for (int b = 0; b < b1; ++b) {
            double pb = 0.0;
            for (const int t : support[1]) {
                if (bucket(top1, t) == b) { pb += target[1][static_cast<std::size_t>(t)]; }
            }
            const double expected = pa * pb * trials;
            if (expected <= 0.0) { continue; }
            const double diff =
                static_cast<double>(observed[static_cast<std::size_t>(a) * b1 + b]) - expected;
            chij += diff * diff / expected;
        }
    }
    const double dofj          = static_cast<double>(b0 * b1 - 1);
    const auto limit           = [](double dof) { return dof + 6.0 * std::sqrt(2.0 * dof); };
    const double tau_tolerance = 5.0 * sd_tau / std::sqrt(static_cast<double>(trials));
    const double mean_observed = tau_sum / trials;
    const double second_mean   = second_tau_sum / trials;
    const bool tau_ok          = std::abs(mean_observed - mean_tau) < tau_tolerance &&
                                 (!chained || std::abs(second_mean - mean_tau) < tau_tolerance);
    std::cout << "p-less block verification V=" << token_domain << (chained ? " chained" : "")
              << ": chi2 t0=" << chi0 << " (" << limit(dof0) << ") t1=" << chi1 << " ("
              << limit(dof1) << ") joint=" << chij << " (" << limit(dofj)
              << ") E[tau]=" << mean_observed
              << (chained ? " / round2 " + std::to_string(second_mean) : "")
              << " exact=" << mean_tau << " tol=" << tau_tolerance << " uncovered=" << uncovered
              << " outside=" << outside << "\n";
    if (outside == 0 && chi0 < limit(dof0) && chi1 < limit(dof1) && chij < limit(dofj) && tau_ok &&
        uncovered > 0.05) {
        return 0;
    }
    std::cerr << "p-less block verification changed the target law or the accepted length\n";
    return 1;
}

bool p_less_support_contains(const std::vector<int>& support, int token) {
    return std::find(support.begin(), support.end(), token) != support.end();
}

struct ChainAcceptObserved {
    std::vector<std::int32_t> licensed;
    std::int32_t count    = 0;
    std::int32_t accepted = 0;
    std::int32_t length   = 0;
    std::int32_t anchor   = 0;
};

ChainAcceptObserved run_chain_accept(const std::vector<std::uint16_t>& logits_bits,
                                     int physical_rows, const std::vector<std::int32_t>& drafts,
                                     std::int32_t initial_length, int token_domain,
                                     ops::SamplingConfig config,
                                     const std::vector<std::int32_t>* selector_ids,
                                     const std::vector<float>* selector_q) {
    const int k    = static_cast<int>(drafts.size());
    const int cols = k + 1;
    std::vector<std::int32_t> targets(static_cast<std::size_t>(cols), 0);
    DeviceBuffer d_targets = to_device(targets);
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_drafts  = to_device(drafts);
    std::vector<std::int32_t> token_counts(static_cast<std::size_t>(token_domain), 0);
    DeviceBuffer d_counts = to_device(token_counts);
    config.token_counts   = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config = device_config(config);
    DeviceBuffer d_length = to_device<std::int32_t>({initial_length});
    DeviceBuffer d_token  = to_device<std::int32_t>({-1});
    DeviceBuffer d_sampled =
        to_device(std::vector<std::int32_t>(static_cast<std::size_t>(cols), 0));
    DeviceBuffer d_num      = to_device<std::int32_t>({-11});
    DeviceBuffer d_accepted = to_device<std::int32_t>({-13});
    DeviceBuffer d_extent   = to_device<std::int32_t>({k});

    Tensor target_t(d_targets.p, DType::I32, {cols});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, cols});
    Tensor draft_t(d_drafts.p, DType::I32, {k});
    Tensor extent(d_extent.p, DType::I32, {1});
    Tensor length(d_length.p, DType::I32, {1});
    Tensor token(d_token.p, DType::I32, {1});
    Tensor sampled(d_sampled.p, DType::I32, {cols});
    Tensor num_sampled(d_num.p, DType::I32, {1});
    Tensor accepted(d_accepted.p, DType::I32, {1});
    DeviceBuffer d_sel_ids;
    DeviceBuffer d_sel_q;
    Tensor sel_ids_t;
    Tensor sel_q_t;
    const Tensor* sel_ids_arg = nullptr;
    const Tensor* sel_q_arg   = nullptr;
    if (selector_ids != nullptr && selector_q != nullptr) {
        const int cap = static_cast<int>(selector_ids->size() / static_cast<std::size_t>(k));
        d_sel_ids     = to_device(*selector_ids);
        d_sel_q       = to_device(*selector_q);
        sel_ids_t     = Tensor(d_sel_ids.p, DType::I32, {cap, k});
        sel_q_t       = Tensor(d_sel_q.p, DType::FP32, {cap, k});
        sel_ids_arg   = &sel_ids_t;
        sel_q_arg     = &sel_q_t;
    }
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(target_t, logits_t, draft_t, extent, length, token,
                                          sampled, num_sampled, accepted, token_domain,
                                          static_cast<const ops::SamplingConfig*>(d_config.p),
                                          workspace, nullptr, sel_ids_arg, sel_q_arg);
    cuda_synchronize();

    ChainAcceptObserved out;
    out.licensed = from_device<std::int32_t>(d_sampled, static_cast<std::size_t>(cols));
    out.count    = from_device<std::int32_t>(d_num, 1)[0];
    out.accepted = from_device<std::int32_t>(d_accepted, 1)[0];
    out.length   = from_device<std::int32_t>(d_length, 1)[0];
    out.anchor   = from_device<std::int32_t>(d_token, 1)[0];
    return out;
}

int check_p_less_chain_invariants(const char* label, const ChainAcceptObserved& got,
                                  const std::vector<float>& logits, int physical_rows,
                                  const std::vector<std::int32_t>& drafts, int token_domain,
                                  const ops::SamplingConfig& config, std::int32_t initial_length) {
    const int k  = static_cast<int>(drafts.size());
    int failures = 0;
    auto fail    = [&](const std::string& msg) {
        std::cerr << label << ": " << msg << '\n';
        ++failures;
    };
    if (got.count < 1 || got.count > k + 1 || got.accepted < 0 || got.accepted + 1 != got.count ||
        got.accepted > k) {
        fail("produced count/accepted is not a valid chain prefix");
        return failures;
    }
    if (got.length != initial_length + got.count) {
        fail("length did not advance by the produced count");
    }
    if (got.anchor != got.licensed[static_cast<std::size_t>(got.accepted)]) {
        fail("anchor is not the correction/bonus token");
    }
    for (int i = 0; i < got.count; ++i) {
        const int token = got.licensed[static_cast<std::size_t>(i)];
        if (token < 0 || token >= token_domain) {
            fail("licensed token " + std::to_string(token) + " is outside token_domain");
            continue;
        }
        if (p_less_token_suppressed(config, token)) {
            fail("licensed suppressed token " + std::to_string(token));
        }
        ops::SamplingConfig hop_cfg = config;
        if (i > 0) { hop_cfg.typical_exclude = -1; }
        const auto support = p_less_support_oracle(logits, physical_rows, i, token_domain, hop_cfg);
        if (support.empty() || !p_less_support_contains(support, token)) {
            fail("licensed token " + std::to_string(token) + " is outside p-less support at hop " +
                 std::to_string(i));
        }
    }
    for (int i = got.count; i <= k; ++i) {
        if (got.licensed[static_cast<std::size_t>(i)] != 0) {
            fail("unused licensed slot was not cleared");
        }
    }
    for (int i = 0; i < got.accepted; ++i) {
        if (got.licensed[static_cast<std::size_t>(i)] != drafts[static_cast<std::size_t>(i)]) {
            fail("accepted prefix does not match the draft chain");
        }
    }
    if (got.accepted < k) {
        const int rejected          = drafts[static_cast<std::size_t>(got.accepted)];
        ops::SamplingConfig hop_cfg = config;
        if (got.accepted > 0) { hop_cfg.typical_exclude = -1; }
        const auto support =
            p_less_support_oracle(logits, physical_rows, got.accepted, token_domain, hop_cfg);
        if (support.size() > 1 &&
            got.licensed[static_cast<std::size_t>(got.accepted)] == rejected) {
            fail("rejected draft " + std::to_string(rejected) +
                 " was re-emitted as the correction");
        }
    }
    return failures;
}

std::vector<float> peaked_p_less_chain_logits(int physical_rows, int token_domain, int cols,
                                              const std::vector<int>& survivors, float peak) {
    std::vector<float> logits(
        static_cast<std::size_t>(physical_rows) * static_cast<std::size_t>(cols), -20.0f);
    for (int col = 0; col < cols; ++col) {
        const std::size_t base =
            static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
        for (int token : survivors) {
            if (token >= 0 && token < token_domain) {
                logits[base + static_cast<std::size_t>(token)] = peak;
            }
        }
        if (physical_rows > token_domain) {
            logits[base + static_cast<std::size_t>(token_domain)]      = 100.0f;
            logits[base + static_cast<std::size_t>(physical_rows - 1)] = 200.0f;
        }
    }
    round_to_bf16(logits);
    return logits;
}

std::vector<float> peaked_p_less_per_column_logits(int physical_rows, int token_domain,
                                                   const std::vector<std::vector<int>>& survivors) {
    const int cols = static_cast<int>(survivors.size());
    std::vector<float> logits(
        static_cast<std::size_t>(physical_rows) * static_cast<std::size_t>(cols), -20.0f);
    for (int col = 0; col < cols; ++col) {
        const std::size_t base =
            static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
        for (int token : survivors[static_cast<std::size_t>(col)]) {
            if (token >= 0 && token < token_domain) {
                logits[base + static_cast<std::size_t>(token)] = 20.0f;
            }
        }
        if (physical_rows > token_domain) {
            logits[base + static_cast<std::size_t>(token_domain)]      = 100.0f;
            logits[base + static_cast<std::size_t>(physical_rows - 1)] = 200.0f;
        }
    }
    round_to_bf16(logits);
    return logits;
}

std::pair<std::vector<std::int32_t>, std::vector<float>>
greedy_selector_q(const std::vector<std::int32_t>& drafts, int cap = 16) {
    // The 16-way shortlist a greedy DFlash2 path select writes: one-hot q at the draft. The
    // accept path consumes selector q under p-less, so it must be the real draft distribution.
    const int k = static_cast<int>(drafts.size());
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * static_cast<std::size_t>(k), 0);
    std::vector<float> q(static_cast<std::size_t>(cap) * static_cast<std::size_t>(k), 0.0f);
    for (int hop = 0; hop < k; ++hop) {
        q[static_cast<std::size_t>(hop) * static_cast<std::size_t>(cap)] = 1.0f;
    }
    for (int hop = 0; hop < k; ++hop) {
        ids[static_cast<std::size_t>(hop) * static_cast<std::size_t>(cap)] =
            drafts[static_cast<std::size_t>(hop)];
        for (int c = 1; c < cap; ++c) {
            ids[static_cast<std::size_t>(hop) * static_cast<std::size_t>(cap) +
                static_cast<std::size_t>(c)] = 2000 + hop * cap + c;
        }
    }
    return {ids, q};
}

int p_less_chain_token_invariants_case(int physical_rows, int token_domain, int k,
                                       bool with_selector_q, unsigned long long seeds,
                                       const char* label) {
    const std::vector<int> survivors{7, 11, 19};
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), 7);
    drafts[0] = 7;
    if (k > 1) { drafts[1] = 11; }
    if (k > 2) { drafts[2] = 19; }
    if (k > 3) { drafts[3] = 7; }
    if (k > 4) { drafts[4] = 11; }
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, k + 1, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature = 2.0f;
    config.p_less      = 1;
    std::vector<std::int32_t> ids;
    std::vector<float> q;
    const std::vector<std::int32_t>* ids_arg = nullptr;
    const std::vector<float>* q_arg          = nullptr;
    if (with_selector_q) {
        auto sel = greedy_selector_q(drafts);
        ids      = std::move(sel.first);
        q        = std::move(sel.second);
        ids_arg  = &ids;
        q_arg    = &q;
    }

    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int rejected_hops                     = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, ids_arg, q_arg);
        failures += check_p_less_chain_invariants(label, got, logits_f, physical_rows, drafts,
                                                  token_domain, config, initial_length);
        if (got.accepted < k) { ++rejected_hops; }
    }
    if (rejected_hops == 0) {
        std::cerr << label << ": never rejected a draft; cannot check residual validity\n";
        ++failures;
    }
    return failures;
}

int p_less_flat_column_c1_accept_case() {
    constexpr int physical_rows = 4096;
    constexpr int token_domain  = 4096;
    constexpr int k             = 1;
    constexpr int draft         = 17;
    std::vector<float> logits_f(static_cast<std::size_t>(physical_rows) * (k + 1), 0.0f);
    round_to_bf16(logits_f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }
    const std::vector<std::int32_t> drafts{draft};
    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    const auto support = p_less_support_oracle(logits_f, physical_rows, 0, token_domain, config);
    if (support != std::vector<int>{0} || p_less_support_contains(support, draft)) {
        std::cerr << "flat C=1 p-less support was not Dirac on min-argmax; |V*|=" << support.size()
                  << '\n';
        return 1;
    }
    int failures = 0;
    for (unsigned long long seed = 1; seed <= 8; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, nullptr, nullptr);
        failures += check_p_less_chain_invariants("speculative p-less flat C=1 accept", got,
                                                  logits_f, physical_rows, drafts, token_domain,
                                                  config, initial_length);
        if (got.accepted != 0 || got.licensed[0] != 0) {
            std::cerr << "flat C=1: draft outside V* was not rejected to min-argmax; accepted="
                      << got.accepted << " correction=" << got.licensed[0] << '\n';
            ++failures;
        }
    }
    return failures;
}

int p_less_out_of_domain_draft_never_licensed_case(int physical_rows, int token_domain,
                                                   unsigned long long seeds, const char* label) {
    constexpr int k = 5;
    const std::vector<int> survivors{3, 11};
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), token_domain + 16);
    if (token_domain + 16 >= physical_rows) { drafts.assign(static_cast<std::size_t>(k), -1); }
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, k + 1, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    auto sel                              = greedy_selector_q(drafts);
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, &sel.first, &sel.second);
        failures += check_p_less_chain_invariants(label, got, logits_f, physical_rows, drafts,
                                                  token_domain, config, initial_length);
        if (got.accepted != 0) {
            std::cerr << label << ": accepted an out-of-domain draft\n";
            ++failures;
        }
    }
    return failures;
}

int p_less_two_token_rejection_emits_other_survivor(int physical_rows, int token_domain,
                                                    unsigned long long seeds, const char* label) {
    constexpr int k     = 5;
    constexpr int draft = 7;
    constexpr int other = 11;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), draft);
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, k + 1, {draft, other}, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    auto sel                              = greedy_selector_q(drafts);
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int rejections                        = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, &sel.first, &sel.second);
        failures += check_p_less_chain_invariants(label, got, logits_f, physical_rows, drafts,
                                                  token_domain, config, initial_length);
        if (got.accepted == 0) {
            ++rejections;
            if (got.licensed[0] != other) {
                std::cerr << label << ": hop-0 rejection emitted " << got.licensed[0]
                          << " instead of the other survivor\n";
                ++failures;
            }
        }
    }
    if (rejections == 0) {
        std::cerr << label << ": p-less never rejected the two-token hop-0 draft\n";
        ++failures;
    }
    return failures;
}

int p_less_typical_exclude_singleton_never_accepts_cycle(int physical_rows, int token_domain,
                                                         unsigned long long seeds,
                                                         const char* label) {
    constexpr int k      = 5;
    constexpr int cycle  = 7;
    constexpr int runner = 11;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), cycle);
    std::vector<float> logits_f(
        static_cast<std::size_t>(physical_rows) * static_cast<std::size_t>(k + 1), -20.0f);
    for (int col = 0; col <= k; ++col) {
        const std::size_t base =
            static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
        logits_f[base + static_cast<std::size_t>(cycle)]  = 20.0f;
        logits_f[base + static_cast<std::size_t>(runner)] = 5.0f;
    }
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    config.typical_exclude                = cycle;
    auto sel                              = greedy_selector_q(drafts);
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, &sel.first, &sel.second);
        if (got.accepted != 0) {
            std::cerr << label
                      << ": hop 0 accepted cyclic draft under typical_exclude seed=" << seed
                      << '\n';
            ++failures;
        }
        if (got.count != 1 || got.licensed[0] != runner) {
            std::cerr << label << ": hop-0 correction " << got.licensed[0]
                      << " is not the runner-up\n";
            ++failures;
        }
    }
    return failures;
}

int p_less_typical_exclude_multi_never_emits_continuation(int physical_rows, int token_domain,
                                                          unsigned long long seeds,
                                                          const char* label) {
    constexpr int k     = 5;
    constexpr int cycle = 7;
    constexpr int other = 11;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), cycle);
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, k + 1, {cycle, other}, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    config.typical_exclude                = cycle;
    auto sel                              = greedy_selector_q(drafts);
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, &sel.first, &sel.second);
        if (got.accepted != 0) {
            std::cerr << label << ": hop 0 accepted excluded continuation seed=" << seed << '\n';
            ++failures;
        }
        if (got.count != 1 || got.licensed[0] != other) {
            std::cerr << label << ": hop-0 correction " << got.licensed[0]
                      << " is not the remaining typical-set member\n";
            ++failures;
        }
    }
    return failures;
}

int p_less_typical_exclude_later_hops_keep_argmax(int physical_rows, int token_domain,
                                                  unsigned long long seeds, const char* label) {
    constexpr int k      = 2;
    constexpr int hop0_a = 5;
    constexpr int hop0_b = 9;
    constexpr int later  = 20;
    constexpr int runner = 21;
    std::vector<std::int32_t> drafts{hop0_a, 99};
    std::vector<float> logits_f(
        static_cast<std::size_t>(physical_rows) * static_cast<std::size_t>(k + 1), -20.0f);
    {
        const std::size_t base  = 0;
        logits_f[base + hop0_a] = 8.0f;
        logits_f[base + hop0_b] = 8.0f;
    }
    for (int col = 1; col <= k; ++col) {
        const std::size_t base =
            static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
        logits_f[base + later]  = 20.0f;
        logits_f[base + runner] = 5.0f;
    }
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    config.typical_exclude                = later;
    auto sel                              = greedy_selector_q(drafts);
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int hop1_seen                         = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, &sel.first, &sel.second);
        if (got.accepted == 0) {
            if (got.licensed[0] != hop0_a && got.licensed[0] != hop0_b) {
                std::cerr << label << ": hop-0 correction left original V\n";
                ++failures;
            }
            continue;
        }
        ++hop1_seen;
        if (got.licensed[0] != hop0_a) {
            std::cerr << label << ": accepted prefix is not the hop-0 draft\n";
            ++failures;
        }
        if (got.licensed[1] != later) {
            std::cerr << label << ": hop 1 applied typical_exclude; got " << got.licensed[1]
                      << " instead of unmodified argmax " << later << '\n';
            ++failures;
        }
    }
    if (hop1_seen == 0) {
        std::cerr << label << ": never accepted hop 0, so later-hop ignore was not observed\n";
        ++failures;
    }
    return failures;
}

struct TreeAcceptObserved {
    std::vector<std::int32_t> licensed;
    std::vector<std::int32_t> path;
    std::int32_t count    = 0;
    std::int32_t accepted = 0;
    std::int32_t length   = 0;
    std::int32_t anchor   = 0;
    std::int32_t column   = 0;
};

TreeAcceptObserved run_tree_accept(const std::vector<std::uint16_t>& logits_bits, int physical_rows,
                                   int width, const std::vector<std::int32_t>& parent,
                                   const std::vector<std::int32_t>& verify_ids, int extent,
                                   int valid, std::int32_t initial_length, int token_domain,
                                   ops::SamplingConfig config, WorkspaceArena* workspace_ptr) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(width), 0);
    DeviceBuffer d_targets = to_device(targets);
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_ids     = to_device(verify_ids);
    DeviceBuffer d_parent  = to_device(parent);
    DeviceBuffer d_valid   = to_device<std::int32_t>({valid});
    DeviceBuffer d_extent  = to_device<std::int32_t>({extent});
    std::vector<std::int32_t> token_counts(static_cast<std::size_t>(token_domain), 0);
    DeviceBuffer d_counts  = to_device(token_counts);
    config.token_counts    = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_config  = device_config(config);
    DeviceBuffer d_length  = to_device<std::int32_t>({initial_length});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1});
    DeviceBuffer d_licensed =
        to_device(std::vector<std::int32_t>(static_cast<std::size_t>(width), 0));
    DeviceBuffer d_lic_count = to_device<std::int32_t>({-1});
    DeviceBuffer d_accepted  = to_device<std::int32_t>({-1});
    DeviceBuffer d_column    = to_device<std::int32_t>({-1});
    DeviceBuffer d_path = to_device(std::vector<std::int32_t>(static_cast<std::size_t>(width), 0));

    Tensor target_t(d_targets.p, DType::I32, {width, 1});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, width, 1});
    Tensor ids_t(d_ids.p, DType::I32, {width, 1});
    Tensor parent_t(d_parent.p, DType::I32, {width, 1});
    Tensor valid_t(d_valid.p, DType::I32, {1});
    Tensor extent_t(d_extent.p, DType::I32, {1});
    Tensor length_t(d_length.p, DType::I32, {1});
    Tensor anchors_t(d_anchors.p, DType::I32, {1});
    Tensor licensed_t(d_licensed.p, DType::I32, {width, 1});
    Tensor lic_count_t(d_lic_count.p, DType::I32, {1});
    Tensor accepted_t(d_accepted.p, DType::I32, {1});
    Tensor column_t(d_column.p, DType::I32, {1});
    Tensor path_t(d_path.p, DType::I32, {width, 1});
    const std::size_t workspace_bytes =
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(token_domain, width, width, 1,
                                                                     1);
    WorkspaceArena local_workspace(std::max<std::size_t>(256, workspace_bytes));
    WorkspaceArena& workspace = workspace_ptr != nullptr ? *workspace_ptr : local_workspace;
    ops::speculative_accept_tree_drafts(
        target_t, logits_t, ids_t, parent_t, valid_t, extent_t, length_t, anchors_t, licensed_t,
        lic_count_t, accepted_t, column_t, path_t, token_domain,
        static_cast<const ops::SamplingConfig*>(d_config.p), workspace, nullptr);
    cuda_synchronize();

    TreeAcceptObserved out;
    out.licensed = from_device<std::int32_t>(d_licensed, static_cast<std::size_t>(width));
    out.path     = from_device<std::int32_t>(d_path, static_cast<std::size_t>(width));
    out.count    = from_device<std::int32_t>(d_lic_count, 1)[0];
    out.accepted = from_device<std::int32_t>(d_accepted, 1)[0];
    out.length   = from_device<std::int32_t>(d_length, 1)[0];
    out.anchor   = from_device<std::int32_t>(d_anchors, 1)[0];
    out.column   = from_device<std::int32_t>(d_column, 1)[0];
    return out;
}

int check_p_less_tree_invariants(const char* label, const TreeAcceptObserved& got,
                                 const std::vector<float>& logits, int physical_rows, int width,
                                 const std::vector<std::int32_t>& parent,
                                 const std::vector<std::int32_t>& verify_ids, int extent, int valid,
                                 int token_domain, const ops::SamplingConfig& config,
                                 std::int32_t initial_length) {
    int failures = 0;
    auto fail    = [&](const std::string& msg) {
        std::cerr << label << ": " << msg << '\n';
        ++failures;
    };
    if (got.count < 1 || got.count > extent + 1 || got.accepted < 0 ||
        got.accepted + 1 != got.count || got.accepted > extent) {
        fail("produced count/accepted is not a valid tree prefix");
        return failures;
    }
    if (got.length != initial_length + got.count) {
        fail("length did not advance by the produced count");
    }
    if (got.anchor != got.licensed[static_cast<std::size_t>(got.accepted)]) {
        fail("anchor is not the correction/bonus token");
    }
    if (got.path[0] != 0) { fail("fold path does not start at the packed root"); }
    if (got.column != got.path[static_cast<std::size_t>(got.accepted)]) {
        fail("accepted_column is not the node that produced the correction");
    }
    for (int i = 0; i <= got.accepted; ++i) {
        const int node = got.path[static_cast<std::size_t>(i)];
        if (node < 0 || node >= valid) {
            fail("fold path node is outside valid_columns");
            continue;
        }
        if (i > 0) {
            const int prev = got.path[static_cast<std::size_t>(i - 1)];
            if (node <= prev) { fail("fold path is not strictly increasing"); }
            if (parent[static_cast<std::size_t>(node)] != prev) {
                fail("fold path is not parent-closed");
            }
        }
        const int token = got.licensed[static_cast<std::size_t>(i)];
        if (token < 0 || token >= token_domain) {
            fail("licensed token " + std::to_string(token) + " is outside token_domain");
            continue;
        }
        if (p_less_token_suppressed(config, token)) {
            fail("licensed suppressed token " + std::to_string(token));
        }
        ops::SamplingConfig hop_cfg = config;
        if (i > 0) { hop_cfg.typical_exclude = -1; }
        const auto support =
            p_less_support_oracle(logits, physical_rows, node, token_domain, hop_cfg);
        if (support.empty() || !p_less_support_contains(support, token)) {
            fail("licensed token " + std::to_string(token) +
                 " is outside p-less support at packed column " + std::to_string(node));
        }
        if (i < got.accepted) {
            const int child = got.path[static_cast<std::size_t>(i) + 1];
            if (verify_ids[static_cast<std::size_t>(child)] != token) {
                fail("accepted hop does not match the child verify id");
            }
        }
    }
    for (int i = got.count; i < width; ++i) {
        if (got.licensed[static_cast<std::size_t>(i)] != 0) {
            fail("unused licensed slot was not cleared");
        }
    }
    return failures;
}

int independent_p_less_sample(const std::vector<std::uint16_t>& packed_logits, int physical_rows,
                              int col, int token_domain, ops::SamplingConfig config,
                              std::int32_t position, std::int32_t purpose) {
    std::vector<std::uint16_t> col_bits(static_cast<std::size_t>(physical_rows));
    const std::size_t base =
        static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
    for (int i = 0; i < physical_rows; ++i) {
        col_bits[static_cast<std::size_t>(i)] = packed_logits[base + static_cast<std::size_t>(i)];
    }
    DeviceBuffer d_logits = to_device(col_bits);
    DeviceBuffer d_out    = to_device<std::int32_t>({-1});
    DeviceBuffer d_pos    = to_device<std::int32_t>({position});
    std::vector<std::int32_t> counts(static_cast<std::size_t>(token_domain), 0);
    DeviceBuffer d_counts = to_device(counts);
    config.token_counts   = static_cast<std::int32_t*>(d_counts.p);
    DeviceBuffer d_cfg    = device_config(config);
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, 1});
    Tensor out_t(d_out.p, DType::I32, {1});
    Tensor pos_t(d_pos.p, DType::I32, {1});
    const std::size_t sample_bytes = ops::sampling_workspace_capacity_bytes(token_domain, 1, 1);
    WorkspaceArena sample_workspace(std::max<std::size_t>(256, sample_bytes));
    ops::sample(logits_t, out_t, token_domain, static_cast<const ops::SamplingConfig*>(d_cfg.p),
                pos_t, purpose, sample_workspace, nullptr);
    cuda_synchronize();
    return from_device<std::int32_t>(d_out, 1)[0];
}

int p_less_typical_exclude_tree_hop0_matches_sample(int physical_rows, int token_domain,
                                                    unsigned long long seeds, const char* label) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{7, 50, 51, 52};
    std::vector<float> logits_f(
        static_cast<std::size_t>(physical_rows) * static_cast<std::size_t>(kWidth), -20.0f);
    for (int col = 0; col < kWidth; ++col) {
        const std::size_t base =
            static_cast<std::size_t>(col) * static_cast<std::size_t>(physical_rows);
        logits_f[base + 7]  = 20.0f;
        logits_f[base + 11] = 5.0f;
    }
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    config.typical_exclude                = 7;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 3,
                                         kWidth, initial_length, token_domain, config, nullptr);
        if (got.accepted != 0 || got.licensed[0] != 11) {
            std::cerr << label << ": tree hop 0 did not Dirac the runner-up\n";
            ++failures;
            continue;
        }
        const int independent =
            independent_p_less_sample(logits_bits, physical_rows, 0, token_domain, config,
                                      initial_length + 1, ops::kSamplePurposeSpeculativeAccept);
        if (got.licensed[0] != independent) {
            std::cerr << label << ": tree correction " << got.licensed[0]
                      << " != independent sample() " << independent << " seed=" << seed << '\n';
            ++failures;
        }
    }
    return failures;
}

int p_less_sample_matches_tree_correction_when_no_child(int physical_rows, int token_domain,
                                                        const char* label) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{7, 50, 51, 52};
    const std::vector<int> survivors{7, 11, 19};
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, kWidth, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    for (unsigned long long seed = 1; seed <= 16ull; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 3,
                                         kWidth, initial_length, token_domain, config, nullptr);
        failures += check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth,
                                                 parent, verify_ids, 3, kWidth, token_domain,
                                                 config, initial_length);
        if (got.accepted != 0) {
            std::cerr << label << ": accepted a child outside p-less support\n";
            ++failures;
            continue;
        }

        const int independent =
            independent_p_less_sample(logits_bits, physical_rows, 0, token_domain, config,
                                      initial_length + 1, ops::kSamplePurposeSpeculativeAccept);
        if (got.licensed[0] != independent) {
            std::cerr << label << ": tree correction " << got.licensed[0]
                      << " != independent sample() " << independent << " seed=" << seed << '\n';
            ++failures;
        }
    }
    return failures;
}

int p_less_tree_hop0_matches_sample_with_live_children(int physical_rows, int token_domain,
                                                       unsigned long long seeds,
                                                       const char* label) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const std::vector<std::int32_t> verify_ids{1, 7, 11, 19};
    const std::vector<int> survivors{7, 11, 19};
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, kWidth, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int accepted_hops                     = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 3,
                                         kWidth, initial_length, token_domain, config, nullptr);
        failures += check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth,
                                                 parent, verify_ids, 3, kWidth, token_domain,
                                                 config, initial_length);
        const int independent =
            independent_p_less_sample(logits_bits, physical_rows, 0, token_domain, config,
                                      initial_length + 1, ops::kSamplePurposeSpeculativeAccept);
        if (got.licensed[0] != independent) {
            std::cerr << label << ": hop 0 " << got.licensed[0] << " != sample() " << independent
                      << " seed=" << seed << '\n';
            ++failures;
        }
        if (got.accepted > 0) { ++accepted_hops; }
    }
    if (accepted_hops == 0) {
        std::cerr << label << ": never extra-accepted a hop-0 child\n";
        ++failures;
    }
    return failures;
}

int p_less_tree_support_spans_tiles_case(int physical_rows, int token_domain,
                                         unsigned long long seeds, const char* label) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1};
    const int high =
        token_domain > 200000 ? 200003 : (token_domain > 1800 ? 1800 : token_domain - 1);
    const std::vector<int> survivors{7, 600, high};
    const std::vector<std::int32_t> verify_ids{1, 7, 600, high};
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, kWidth, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int seen_tile0                        = 0;
    int seen_later                        = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 3,
                                         kWidth, initial_length, token_domain, config, nullptr);
        failures += check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth,
                                                 parent, verify_ids, 3, kWidth, token_domain,
                                                 config, initial_length);
        const int independent =
            independent_p_less_sample(logits_bits, physical_rows, 0, token_domain, config,
                                      initial_length + 1, ops::kSamplePurposeSpeculativeAccept);
        if (got.licensed[0] != independent) {
            std::cerr << label << ": hop 0 " << got.licensed[0] << " != sample() " << independent
                      << " seed=" << seed << '\n';
            ++failures;
        }
        if (got.licensed[0] < 512) {
            ++seen_tile0;
        } else {
            ++seen_later;
        }
    }
    if (seen_later == 0) {
        std::cerr << label << ": every hop-0 draw stayed in tile 0 (0-511); saw " << seen_tile0
                  << " draws, never 600/" << high << '\n';
        ++failures;
    }
    return failures;
}

int p_less_tree_valid_columns_hides_later_children(int physical_rows, int token_domain,
                                                   const char* label) {
    constexpr int kWidth = 12;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
    const std::vector<std::int32_t> verify_ids{1, 50, 51, 52, 53, 7, 11, 19, 7, 11, 19, 7};
    const std::vector<int> survivors{7, 11, 19};
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, kWidth, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    constexpr int kValid                  = 4;
    int failures                          = 0;
    for (unsigned long long seed = 1; seed <= 16ull; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 7,
                                         kValid, initial_length, token_domain, config, nullptr);
        failures += check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth,
                                                 parent, verify_ids, 7, kValid, token_domain,
                                                 config, initial_length);
        if (got.accepted != 0) {
            std::cerr << label << ": accepted a child at column " << got.path[1]
                      << " outside valid_columns=" << kValid << '\n';
            ++failures;
        }
        for (int i = 0; i < got.count; ++i) {
            if (got.path[static_cast<std::size_t>(i)] >= kValid) {
                std::cerr << label << ": fold path visited packed column "
                          << got.path[static_cast<std::size_t>(i)] << " >= valid_columns\n";
                ++failures;
            }
        }
    }
    return failures;
}

int p_less_tree_column_local_support_case(int physical_rows, int token_domain,
                                          unsigned long long seeds, const char* label) {
    constexpr int kWidth = 12;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
    const std::vector<std::int32_t> verify_ids{1, 600, 1200, 1800, 50, 51, 52, 53, 54, 55, 56, 57};
    std::vector<std::vector<int>> survivors(kWidth);
    survivors[0] = {600, 1200};
    survivors[1] = {1800};
    survivors[2] = {7};
    survivors[3] = {11};
    for (int col = 4; col < kWidth; ++col) { survivors[static_cast<std::size_t>(col)] = {19}; }
    auto logits_f = peaked_p_less_per_column_logits(physical_rows, token_domain, survivors);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int accepted_first                    = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 7,
                                         kWidth, initial_length, token_domain, config, nullptr);
        failures += check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth,
                                                 parent, verify_ids, 7, kWidth, token_domain,
                                                 config, initial_length);
        const int hop0 =
            independent_p_less_sample(logits_bits, physical_rows, 0, token_domain, config,
                                      initial_length + 1, ops::kSamplePurposeSpeculativeAccept);
        if (got.licensed[0] != hop0) {
            std::cerr << label << ": hop 0 " << got.licensed[0] << " != sample() " << hop0
                      << " seed=" << seed << '\n';
            ++failures;
        }
        if (got.accepted >= 1) {
            ++accepted_first;
            if (got.licensed[0] == 600) {
                if (got.licensed[1] != 1800) {
                    std::cerr << label
                              << ": after accepting child 600, hop 1 used another column's "
                              << got.licensed[1] << '\n';
                    ++failures;
                }
                const int hop1 = independent_p_less_sample(logits_bits, physical_rows, 1,
                                                           token_domain, config, initial_length + 2,
                                                           ops::kSamplePurposeSpeculativeAccept);
                if (got.licensed[1] != hop1) {
                    std::cerr << label << ": after 600, hop 1 " << got.licensed[1]
                              << " != sample(col 1) " << hop1 << " seed=" << seed << '\n';
                    ++failures;
                }
            }
        }
        if (got.licensed[0] < 512 &&
            !p_less_support_contains(
                p_less_support_oracle(logits_f, physical_rows, 0, token_domain, config),
                got.licensed[0])) {
            std::cerr << label << ": hop 0 emitted tile-0 token " << got.licensed[0] << '\n';
            ++failures;
        }
    }
    if (accepted_first == 0) {
        std::cerr << label << ": never accepted the hop-0 child; column-local support untested\n";
        ++failures;
    }
    return failures;
}

int p_less_tree_dirty_workspace_replay_case(int physical_rows, int token_domain,
                                            const char* label) {
    constexpr int kWidth = 12;
    const std::vector<std::int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5};
    const std::vector<std::int32_t> verify_ids{1, 7, 11, 19, 7, 11, 19, 7, 11, 19, 7, 11};
    const std::vector<int> survivors{7, 11, 19};
    auto logits_f =
        peaked_p_less_chain_logits(physical_rows, token_domain, kWidth, survivors, 20.0f);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature = 2.0f;
    config.p_less      = 1;
    const std::size_t workspace_bytes =
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(token_domain, kWidth, kWidth,
                                                                     1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    cuda_check(cudaMemset(workspace.base(), 0xFF, workspace.capacity()), "dirty tree workspace");

    int failures        = 0;
    std::int32_t length = 40;
    for (unsigned long long seed = 1; seed <= 8ull; ++seed) {
        config.seed = seed;
        workspace.reset();
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 7,
                                         kWidth, length, token_domain, config, &workspace);
        failures +=
            check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth, parent,
                                         verify_ids, 7, kWidth, token_domain, config, length);
        length = got.length;
    }
    return failures;
}

int p_less_chain_column_local_support_case(int physical_rows, int token_domain,
                                           unsigned long long seeds, const char* label) {
    constexpr int k = 5;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), 600);
    drafts[0] = 600;
    drafts[1] = 1800;
    std::vector<std::vector<int>> survivors(k + 1);
    survivors[0] = {600, 1200};
    survivors[1] = {1800};
    for (int col = 2; col <= k; ++col) { survivors[static_cast<std::size_t>(col)] = {7, 11}; }
    auto logits_f = peaked_p_less_per_column_logits(physical_rows, token_domain, survivors);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int accepted_first                    = 0;
    for (unsigned long long seed = 1; seed <= seeds; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, nullptr, nullptr);
        failures += check_p_less_chain_invariants(label, got, logits_f, physical_rows, drafts,
                                                  token_domain, config, initial_length);
        if (got.accepted >= 1) {
            ++accepted_first;
            if (got.licensed[1] != 1800) {
                std::cerr << label << ": hop 1 used column 0's support, emitted " << got.licensed[1]
                          << '\n';
                ++failures;
            }
        }
    }
    if (accepted_first == 0) {
        std::cerr << label << ": never accepted hop 0; column-local chain support untested\n";
        ++failures;
    }
    return failures;
}

int p_less_tree_later_hops_sample_target(int physical_rows, int token_domain, const char* label) {
    constexpr int kWidth = 4;
    const std::vector<std::int32_t> parent{-1, 0, 1, 1};
    const std::vector<std::int32_t> verify_ids{1, 7, 11, 19};
    std::vector<std::vector<int>> survivors(kWidth);
    survivors[0]  = {7};
    survivors[1]  = {3, 11};
    survivors[2]  = {19};
    survivors[3]  = {19};
    auto logits_f = peaked_p_less_per_column_logits(physical_rows, token_domain, survivors);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int second                            = 0;
    for (unsigned long long seed = 1; seed <= 64ull; ++seed) {
        config.seed    = seed;
        const auto got = run_tree_accept(logits_bits, physical_rows, kWidth, parent, verify_ids, 3,
                                         kWidth, initial_length, token_domain, config, nullptr);
        failures += check_p_less_tree_invariants(label, got, logits_f, physical_rows, kWidth,
                                                 parent, verify_ids, 3, kWidth, token_domain,
                                                 config, initial_length);
        if (got.licensed[0] != 7) {
            std::cerr << label << ": hop 0 " << got.licensed[0]
                      << " != unique child 7 seed=" << seed << '\n';
            ++failures;
        }
        second += got.licensed[1] == 11;
    }
    // Independent FP64 support oracle plus symmetry: the two equal represented
    // logits have probability 1/2 each. A greedy later hop has zero second draws.
    const auto support = p_less_support_oracle(logits_f, physical_rows, 1, token_domain, config);
    if (support != std::vector<int>{3, 11} || second < 16 || second > 48) {
        std::cerr << label
                  << ": later-hop distribution differs from equiprobable target: " << second
                  << "/64 second-token draws\n";
        ++failures;
    }
    return failures;
}

int p_less_chain_later_hops_sample_target(int physical_rows, int token_domain, const char* label,
                                          bool bonus = false) {
    constexpr int k = 5;
    std::vector<std::int32_t> drafts(static_cast<std::size_t>(k), 11);
    drafts[0] = 7;
    std::vector<std::vector<int>> survivors(k + 1);
    survivors[0] = {7};
    survivors[1] = {3, 11};
    for (int col = 2; col <= k; ++col) { survivors[static_cast<std::size_t>(col)] = {3, 11}; }
    if (bonus) {
        std::fill(drafts.begin(), drafts.end(), 7);
        for (int col = 0; col < k; ++col) { survivors[col] = {7}; }
    }
    const int sampled_column = bonus ? k : 1;
    auto logits_f = peaked_p_less_per_column_logits(physical_rows, token_domain, survivors);
    std::vector<std::uint16_t> logits_bits(logits_f.size());
    for (std::size_t i = 0; i < logits_f.size(); ++i) { logits_bits[i] = f32_to_bf16(logits_f[i]); }

    ops::SamplingConfig config{};
    config.temperature                    = 2.0f;
    config.p_less                         = 1;
    constexpr std::int32_t initial_length = 40;
    int failures                          = 0;
    int second                            = 0;
    for (unsigned long long seed = 1; seed <= 64ull; ++seed) {
        config.seed    = seed;
        const auto got = run_chain_accept(logits_bits, physical_rows, drafts, initial_length,
                                          token_domain, config, nullptr, nullptr);
        failures += check_p_less_chain_invariants(label, got, logits_f, physical_rows, drafts,
                                                  token_domain, config, initial_length);
        if (got.licensed[0] != 7) {
            std::cerr << label << ": hop 0 " << got.licensed[0]
                      << " != unique draft 7 seed=" << seed << '\n';
            ++failures;
        }
        second += got.licensed[sampled_column] == 11;
    }
    // Independent FP64 support oracle plus symmetry: the two equal represented
    // logits have probability 1/2 each. A greedy later hop has zero second draws.
    const auto support =
        p_less_support_oracle(logits_f, physical_rows, sampled_column, token_domain, config);
    if (support != std::vector<int>{3, 11} || second < 16 || second > 48) {
        std::cerr << label
                  << ": later-hop distribution differs from equiprobable target: " << second
                  << "/64 second-token draws\n";
        ++failures;
    }
    return failures;
}

int batched_selector_row_isolation_case() {
    constexpr int token_domain = 64;
    constexpr int k            = 1;
    constexpr int batch        = 2;
    constexpr int columns      = k + 1;
    constexpr int cap          = 16;
    const std::vector<std::int32_t> drafts{7, 9};
    const std::vector<std::int32_t> targets{7, 11, 3, 11};
    std::vector<float> logits(static_cast<std::size_t>(token_domain) * columns * batch, -20.0f);
    logits[7]                                                                    = 20.0f;
    logits[static_cast<std::size_t>(token_domain) + 11]                          = 20.0f;
    logits[static_cast<std::size_t>(columns) * token_domain + 3]                 = 20.0f;
    logits[static_cast<std::size_t>(columns) * token_domain + token_domain + 11] = 20.0f;
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * k * batch, 0);
    std::vector<float> q(static_cast<std::size_t>(cap) * k * batch, 0.0f);
    ids[0]   = 7;
    q[0]     = 0.5f;
    ids[cap] = 9;
    q[cap]   = 0.5f;

    DeviceBuffer d_targets = to_device(targets);
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_extents = to_device<std::int32_t>({k, k});
    DeviceBuffer d_lengths = to_device<std::int32_t>({40, 80});
    DeviceBuffer d_anchors = to_device<std::int32_t>({-1, -1});
    DeviceBuffer d_licensed(static_cast<std::size_t>(columns) * batch * sizeof(std::int32_t));
    DeviceBuffer d_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer d_sel_ids = to_device(ids);
    DeviceBuffer d_sel_q   = to_device(q);
    std::vector<std::int32_t> token_counts(token_domain, 0);
    DeviceBuffer d_token_counts = to_device(token_counts);
    ops::SamplingConfig config{};
    config.temperature  = 1.0f;
    config.top_k        = 1;
    config.seed         = 7ull;
    config.token_counts = static_cast<std::int32_t*>(d_token_counts.p);
    const std::vector<ops::SamplingConfig> configs{config, config};
    DeviceBuffer d_configs = to_device(configs);

    Tensor targets_t(d_targets.p, DType::I32, {columns, batch});
    Tensor logits_t(d_logits.p, DType::BF16, {token_domain, columns, batch});
    Tensor draft_t(d_drafts.p, DType::I32, {k, batch});
    Tensor extents(d_extents.p, DType::I32, {batch});
    Tensor lengths(d_lengths.p, DType::I32, {batch});
    Tensor anchors(d_anchors.p, DType::I32, {batch});
    Tensor licensed(d_licensed.p, DType::I32, {columns, batch});
    Tensor lic_counts(d_counts.p, DType::I32, {batch});
    Tensor accepted(d_accepted.p, DType::I32, {batch});
    Tensor sel_ids_t(d_sel_ids.p, DType::I32, {cap, k, batch});
    Tensor sel_q_t(d_sel_q.p, DType::FP32, {cap, k, batch});
    const std::size_t workspace_bytes =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch,
                                                                       batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    ops::speculative_accept_greedy_drafts(targets_t, logits_t, draft_t, extents, lengths, anchors,
                                          licensed, lic_counts, accepted, token_domain,
                                          static_cast<const ops::SamplingConfig*>(d_configs.p),
                                          workspace, nullptr, &sel_ids_t, &sel_q_t);
    cuda_synchronize();

    int failures = verify_exact(
        "batched selector licensed",
        from_device<std::int32_t>(d_licensed, static_cast<std::size_t>(columns) * batch),
        {7, 11, 3, 0});
    failures += verify_exact("batched selector accepted",
                             from_device<std::int32_t>(d_accepted, batch), {1, 0});
    failures +=
        verify_exact("batched selector counts", from_device<std::int32_t>(d_counts, batch), {2, 1});
    failures += verify_exact("batched selector lengths",
                             from_device<std::int32_t>(d_lengths, batch), {42, 81});
    failures += verify_exact("batched selector anchors",
                             from_device<std::int32_t>(d_anchors, batch), {11, 3});
    return failures;
}

int select_hidden_case(int rows, int columns, int accepted_value) {
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(rows) * columns);
    for (int col = 0; col < columns; ++col) {
        for (int row = 0; row < rows; ++row) {
            hidden[static_cast<std::size_t>(col) * rows + row] =
                static_cast<std::uint16_t>(0x0100u + ((col * 257 + row * 13) & 0x7fffu));
        }
    }
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows));
    std::copy_n(hidden.begin() + static_cast<std::ptrdiff_t>(accepted_value) * rows, rows,
                expected.begin());

    DeviceBuffer d_hidden   = to_device(hidden);
    DeviceBuffer d_accepted = to_device<std::int32_t>({accepted_value});
    GuardedDeviceBuffer d_out(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
    d_out.fill(0xcd);
    Tensor hidden_tensor(d_hidden.p, DType::BF16, {rows, columns});
    Tensor accepted(d_accepted.p, DType::I32, {1});
    Tensor out(d_out.data(), DType::BF16, {rows, 1});
    ops::speculative_select_accepted_hidden(hidden_tensor, accepted, out, nullptr);
    cuda_synchronize();

    const std::string label =
        "speculative select D=" + std::to_string(rows) + " A=" + std::to_string(accepted_value);
    int failures = verify_exact((label + " output").c_str(),
                                read<std::uint16_t>(d_out, expected.size()), expected);
    failures += verify_exact((label + " hidden unchanged").c_str(),
                             from_device<std::uint16_t>(d_hidden, hidden.size()), hidden);
    failures += verify_exact((label + " accepted unchanged").c_str(),
                             from_device<std::int32_t>(d_accepted, 1), {accepted_value});
    failures += d_out.verify_guards((label + " output guards").c_str());
    return failures;
}

int remap_case(int token_count) {
    constexpr int map_size = 131072;
    std::vector<std::int32_t> id_map(map_size);
    for (int i = 0; i < map_size; ++i) {
        const auto value                    = 65537u * static_cast<std::uint32_t>(i) + 17u;
        id_map[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(value & (map_size - 1u));
    }
    std::vector<std::int32_t> proposals(static_cast<std::size_t>(token_count));
    for (int i = 0; i < token_count; ++i) {
        proposals[static_cast<std::size_t>(i)] =
            i == 0 ? 0 : (i == token_count - 1 ? map_size - 1 : (7919 * i) & (map_size - 1));
    }
    std::vector<std::int32_t> expected(proposals.size());
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        expected[i] = id_map[static_cast<std::size_t>(proposals[i])];
    }

    DeviceBuffer d_map = to_device(id_map);
    GuardedDeviceBuffer d_proposals(proposals.size() * sizeof(std::int32_t));
    initialize(d_proposals, proposals);
    Tensor proposal_tensor(d_proposals.data(), DType::I32, {token_count});
    ops::proposal_remap_token_ids(proposal_tensor, static_cast<const std::int32_t*>(d_map.p),
                                  map_size, nullptr);
    cuda_synchronize();

    const std::string label = "proposal remap T=" + std::to_string(token_count);
    int failures = verify_exact((label + " in-place output").c_str(),
                                read<std::int32_t>(d_proposals, proposals.size()), expected);
    failures += verify_exact((label + " map unchanged").c_str(),
                             from_device<std::int32_t>(d_map, id_map.size()), id_map);
    failures += d_proposals.verify_guards((label + " guards").c_str());
    return failures;
}

int column_eligibility_cases(int domain, int physical) {
    const int stride = (domain + 31) / 32 + 3;
    std::vector<std::uint32_t> masks(5 * static_cast<std::size_t>(stride), 0);
    const std::vector<int> allowed{22, 31, 44, 41, 55};
    for (int col = 0; col < 5; ++col) {
        const std::size_t mask_base = static_cast<std::size_t>(col) * stride;
        masks[mask_base + allowed[col] / 32] |= 1u << (allowed[col] % 32);
        masks[mask_base] |= 1u << 8; // explicitly suppressed despite grammar eligibility
    }
    DeviceBuffer device_masks = to_device(masks);
    std::vector<std::int32_t> counts(domain, 0);
    int failures = 0;
    for (int p_less : {0, 1}) {
        ops::SamplingConfig cfg{};
        cfg.temperature                 = 2;
        cfg.p_less                      = p_less;
        cfg.seed                        = 42;
        cfg.allowed_token_words         = static_cast<const std::uint32_t*>(device_masks.p);
        cfg.allowed_token_column_stride = stride;
        cfg.suppressed_token_count      = 1;
        cfg.suppressed_tokens[0]        = 8;
        const std::string label =
            "column eligibility V=" + std::to_string(domain) + " p_less=" + std::to_string(p_less);
        // The independent expected law is a singleton after intersecting eligibility
        // and explicit suppression. A much larger forbidden logit must have no mass.
        const auto chain_logits = peaked_column_logits(physical, 3, {0, 0, 0});
        const std::vector<std::int32_t> drafts{22, 31};
        failures +=
            execute_accept_case(label + " chain", {0, 0, 0}, chain_logits, physical, drafts, 40,
                                domain, cfg, counts, accept_state_oracle(drafts, 2, 44, 40));
        const std::vector<std::int32_t> invalid_drafts{22, 8};
        failures += execute_accept_case(label + " correction", {0, 0, 0}, chain_logits, physical,
                                        invalid_drafts, 40, domain, cfg, counts,
                                        accept_state_oracle(invalid_drafts, 1, 31, 40));
        // Traversal 0 -> 2 -> 4: selecting a mask by depth instead of node is wrong.
        failures += execute_tree_case(label + " tree", domain, physical, 5, {-1, 0, 0, 1, 2},
                                      {7, 11, 22, 33, 44}, {0, 0, 0, 0, 0},
                                      peaked_column_logits(physical, 5, {0, 0, 0, 0, 0}), 4, 5, cfg,
                                      counts, {22, 44, 55, 0, 0}, 2, 4, {0, 2, 4, 0, 0});
    }
    failures += verify_exact("eligibility masks unchanged",
                             from_device<std::uint32_t>(device_masks, masks.size()), masks);
    return failures;
}

int column_eligibility_publication_cases() {
    int failures = 0;
    // Fresh workspaces alternate truncated and p-less chain/tree sampling. Varying CTA arrival
    // order across launches exercises publication of group 0's singleton column distributions.
    for (int replay = 0; replay < 8; ++replay) {
        failures += column_eligibility_cases(248077, 248320);
    }
    return failures;
}

// Proposal calibration against an FP64 oracle: per (temperature g, hop j, row b), the overlap
// sum_c min(p'_j(c), q_j(c)^(T_d/T_g) / Z) between the independent p-less target law of verify
// column j and the recorded proposal re-tempered to T_g. Row 0 is p-less with T_d = 0.6, a typical
// exclusion on a supported candidate (hop 0 only), and extent 2 < K so hop 2 is undrafted; row 1
// draws greedy drafts (draft_temperature 0), so every row-1 entry is -1.
int p_less_proposal_calibration_case() {
    constexpr int physical_rows = 248320;
    constexpr int token_domain  = 248077;
    constexpr int k             = 3;
    constexpr int cols          = k + 1;
    constexpr int batch         = 2;
    constexpr int cap           = 16;
    constexpr int active        = 48;
    constexpr int grid          = ops::kPLessProposalCalibrationTemperatureCount;
    constexpr float draft_temp  = 0.6f;
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * cols * batch, -20.0f);
    for (int b = 0; b < batch; ++b) {
        for (int col = 0; col < cols; ++col) {
            const std::size_t base = static_cast<std::size_t>(b * cols + col) * physical_rows;
            for (int t = 0; t < active; ++t) {
                logits[base + static_cast<std::size_t>(t)] =
                    2.0f * std::sin((0.6f + 0.11f * static_cast<float>(col + b)) *
                                    static_cast<float>(t)) +
                    0.05f * static_cast<float>(t);
            }
            for (int t = token_domain; t < physical_rows; ++t) {
                logits[base + static_cast<std::size_t>(t)] = 100.0f;
            }
        }
    }
    round_to_bf16(logits);
    std::vector<std::uint16_t> logits_bits(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) { logits_bits[i] = f32_to_bf16(logits[i]); }

    // Selector layout [C,K,B]: (b, h) owns entries [(b*K + h)*C, +C). Distinct ids per hop.
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cap) * k * batch);
    std::vector<float> q(ids.size());
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < k; ++h) {
            const std::size_t base = static_cast<std::size_t>(b * k + h) * cap;
            double qsum            = 0.0;
            for (int c = 0; c < cap; ++c) {
                ids[base + c]  = (c * (5 + 2 * h) + 1 + h + b) % active;
                const double w = std::exp(0.9 * std::cos(0.7 * static_cast<double>(c + h + b)));
                q[base + c]    = static_cast<float>(w);
                qsum += w;
            }
            for (int c = 0; c < cap; ++c) {
                q[base + c] = static_cast<float>(static_cast<double>(q[base + c]) / qsum);
            }
        }
    }

    std::vector<ops::SamplingConfig> configs(batch);
    for (auto& config : configs) {
        config.temperature = 1.5f;
        config.p_less      = 1;
    }
    configs[0].draft_temperature = draft_temp;
    {
        const std::vector<int> support =
            p_less_support_oracle(logits, physical_rows, 0, token_domain, configs[0]);
        for (int c = 0; c < cap && configs[0].typical_exclude < 0; ++c) {
            if (std::find(support.begin(), support.end(), ids[static_cast<std::size_t>(c)]) !=
                support.end()) {
                configs[0].typical_exclude = ids[static_cast<std::size_t>(c)];
            }
        }
        if (support.size() < 2 || configs[0].typical_exclude < 0) {
            std::fprintf(stderr, "p_less_proposal_calibration: fixture lacks an excludable "
                                 "supported candidate\n");
            return 1;
        }
    }
    const std::vector<std::int32_t> extents{2, k};

    DeviceBuffer d_targets = to_device(std::vector<std::int32_t>(cols * batch, 0));
    DeviceBuffer d_logits  = to_device(logits_bits);
    DeviceBuffer d_drafts  = to_device(std::vector<std::int32_t>(k * batch, 0));
    DeviceBuffer d_extent  = to_device(extents);
    DeviceBuffer d_sel_ids = to_device(ids);
    DeviceBuffer d_sel_q   = to_device(q);
    DeviceBuffer d_config  = to_device(configs);
    GuardedDeviceBuffer d_length(batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_token(batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_licensed(static_cast<std::size_t>(cols) * batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_num(batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_accepted(batch * sizeof(std::int32_t));
    GuardedDeviceBuffer d_calibration(static_cast<std::size_t>(grid) * k * batch * sizeof(float));
    initialize(d_length, std::vector<std::int32_t>(batch, 10));
    Tensor targets(d_targets.p, DType::I32, {cols, batch});
    Tensor logits_t(d_logits.p, DType::BF16, {physical_rows, cols, batch});
    Tensor draft_tensor(d_drafts.p, DType::I32, {k, batch});
    Tensor extent(d_extent.p, DType::I32, {batch});
    Tensor length(d_length.data(), DType::I32, {batch});
    Tensor token(d_token.data(), DType::I32, {batch});
    Tensor licensed(d_licensed.data(), DType::I32, {cols, batch});
    Tensor num(d_num.data(), DType::I32, {batch});
    Tensor accepted(d_accepted.data(), DType::I32, {batch});
    Tensor sel_ids_t(d_sel_ids.p, DType::I32, {cap, k, batch});
    Tensor sel_q_t(d_sel_q.p, DType::FP32, {cap, k, batch});
    Tensor calibration(d_calibration.data(), DType::FP32, {grid, k, batch});
    WorkspaceArena workspace(
        std::max<std::size_t>(256, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                                       token_domain, k, k, batch, batch)));
    ops::speculative_accept_greedy_drafts(targets, logits_t, draft_tensor, extent, length, token,
                                          licensed, num, accepted, token_domain,
                                          static_cast<const ops::SamplingConfig*>(d_config.p),
                                          workspace, nullptr, &sel_ids_t, &sel_q_t, &calibration);
    const std::vector<float> got =
        read<float>(d_calibration, static_cast<std::size_t>(grid) * k * batch);

    int failures = 0;
    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < k; ++h) {
            const bool scored = b == 0 && h < extents[static_cast<std::size_t>(b)];
            std::vector<double> target(cap, 0.0);
            if (scored) {
                ops::SamplingConfig config = configs[static_cast<std::size_t>(b)];
                if (h > 0) { config.typical_exclude = -1; }
                const int flat_col = b * cols + h;
                const std::vector<int> supp =
                    p_less_support_oracle(logits, physical_rows, flat_col, token_domain, config);
                const std::size_t base = static_cast<std::size_t>(flat_col) * physical_rows;
                double max_scaled      = -1e30;
                for (const int t : supp) {
                    max_scaled = std::max(max_scaled, logits[base + t] / 1.5);
                }
                double z = 0.0;
                for (const int t : supp) { z += std::exp(logits[base + t] / 1.5 - max_scaled); }
                for (int c = 0; c < cap; ++c) {
                    const int id = ids[static_cast<std::size_t>(b * k + h) * cap + c];
                    if (std::find(supp.begin(), supp.end(), id) != supp.end()) {
                        target[static_cast<std::size_t>(c)] =
                            std::exp(logits[base + id] / 1.5 - max_scaled) / z;
                    }
                }
            }
            for (int g = 0; g < grid; ++g) {
                const float value =
                    got[(static_cast<std::size_t>(b) * k + static_cast<std::size_t>(h)) * grid +
                        static_cast<std::size_t>(g)];
                double expected = -1.0;
                if (scored) {
                    const double ratio = draft_temp / ops::kPLessProposalCalibrationTemperatures[g];
                    std::vector<double> retempered(cap);
                    double z = 0.0;
                    for (int c = 0; c < cap; ++c) {
                        retempered[static_cast<std::size_t>(c)] = std::pow(
                            static_cast<double>(q[static_cast<std::size_t>(b * k + h) * cap + c]),
                            ratio);
                        z += retempered[static_cast<std::size_t>(c)];
                    }
                    expected = 0.0;
                    for (int c = 0; c < cap; ++c) {
                        expected += std::min(target[static_cast<std::size_t>(c)],
                                             retempered[static_cast<std::size_t>(c)] / z);
                    }
                }
                if (!(std::abs(static_cast<double>(value) - expected) <= 2e-4)) {
                    std::fprintf(stderr,
                                 "p_less_proposal_calibration b=%d hop=%d g=%d got %.6f "
                                 "expected %.6f\n",
                                 b, h, g, static_cast<double>(value), expected);
                    ++failures;
                }
            }
        }
    }
    return failures;
}

// Every chain-verify route once at its boundary shapes: deterministic and small-sample cases that
// each issue a handful of launches. This list is the test's `--sanitizer` scope.
int run_route_cases() {
    int failures = 0;
    failures += p_less_proposal_calibration_case();
    failures += column_eligibility_cases(64, 64);
    failures += column_eligibility_cases(4096, 4096);
    failures += column_eligibility_publication_cases();
    const std::size_t k15 =
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 1);
    if (k15 == 0 || k15 != ops::sampling_workspace_capacity_bytes(257, 16, 16) ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 16, 16, 1, 1) != 0 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 1, 16, 1, 1) != k15 ||
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 15, 15, 1, 2) !=
            2 * k15) {
        std::cerr << "speculative accept workspace did not close over K+1 sampling columns\n";
        ++failures;
    }
    failures += expect_invalid_argument(
        [&] {
            return ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(257, 0, 15, 1, 1);
        },
        "speculative accept workspace accepted an invalid draft interval");
    for (const int k : {1, 5, 15}) failures += prepare_verify_case(k);
    failures += greedy_accept_case(1, 0);
    failures += greedy_accept_case(5, 2);
    failures += greedy_accept_case(5, 5);
    failures += greedy_accept_case(15, 7, 257);
    failures += deterministic_sampling_case();
    failures += suppressed_bonus_case();
    failures += suppressed_draft_rejection_case(64);
    failures += suppressed_draft_rejection_case(257);
    failures += p_less_deterministic_accept_case();
    failures += p_less_flat_column_c1_accept_case();
    failures += p_less_suppressed_bonus_case();
    failures += p_less_suppressed_draft_rejection_case(64);
    failures += p_less_suppressed_draft_rejection_case(257);
    failures += p_less_suppressed_distractor_accept_case();
    failures += batched_sampling_workspace_stride_case(257, 2, false);
    // Mistral 5 Nano's vocabulary and lane counts.
    failures += batched_sampling_workspace_stride_case(262144, 16, false);
    failures += batched_sampling_workspace_stride_case(262144, 16, true);
    failures += batched_sampling_workspace_stride_case(262144, 24, false);
    failures += batched_sampling_workspace_stride_case(262144, 24, true);
    failures += select_hidden_case(5120, 6, 0);
    failures += select_hidden_case(5120, 6, 5);
    failures += select_hidden_case(2048, 16, 7);
    failures += remap_case(1);
    failures += remap_case(15);
    failures += remap_case(120);
    failures += greedy_ignores_selector_case();
    failures += onehot_selector_matches_null_case();
    failures += zero_q_rejects_and_corrects_case(64);
    failures += zero_q_rejects_and_corrects_case(257);
    failures += fractional_q_accepts_when_p_covers_q();
    failures += fractional_q_rejects_when_p_is_zero();
    failures += residual_p_minus_q_prefers_uncovered_mass();
    failures += p_less_fractional_q_residual_does_not_reemit_draft(
        64, 64, 11, "p-less fractional q residual does not re-emit draft V=64");
    failures += p_less_fractional_q_residual_does_not_reemit_draft(
        248320, 248077, 600, "DFlash2 p-less fractional q residual does not re-emit draft");
    failures += p_less_chain_token_invariants_case(
        64, 64, 5, true, 48ull, "p-less adaptive-DFlash k=5 selector q token invariants V=64");
    failures += p_less_chain_token_invariants_case(
        64, 64, 5, false, 32ull, "p-less adaptive-DFlash k=5 one-hot q token invariants V=64");
    failures += p_less_chain_token_invariants_case(
        248320, 248077, 5, true, 8ull, "DFlash2 p-less adaptive k=5 selector q token invariants");
    failures += p_less_out_of_domain_draft_never_licensed_case(
        64, 64, 16ull, "p-less out-of-domain draft is never licensed V=64");
    failures += p_less_out_of_domain_draft_never_licensed_case(
        248320, 248077, 4ull, "DFlash2 p-less out-of-domain draft is never licensed");
    failures += p_less_two_token_rejection_emits_other_survivor(
        64, 64, 64ull, "p-less two-survivor rejection emits the other token V=64");
    failures += p_less_two_token_rejection_emits_other_survivor(
        248320, 248077, 8ull, "DFlash2 p-less two-survivor rejection emits the other token");
    failures += p_less_typical_exclude_singleton_never_accepts_cycle(
        64, 64, 16ull, "p-less typical_exclude singleton rejects cyclic draft V=64");
    failures += p_less_typical_exclude_singleton_never_accepts_cycle(
        248320, 248077, 4ull, "DFlash2 p-less typical_exclude singleton rejects cyclic draft");
    failures += p_less_typical_exclude_multi_never_emits_continuation(
        64, 64, 16ull, "p-less typical_exclude multi-support never emits c V=64");
    failures += p_less_typical_exclude_multi_never_emits_continuation(
        248320, 248077, 4ull, "DFlash2 p-less typical_exclude multi-support never emits c");
    failures += p_less_typical_exclude_later_hops_keep_argmax(
        64, 64, 48ull, "p-less typical_exclude later hops keep argmax V=64");
    failures += p_less_typical_exclude_later_hops_keep_argmax(
        2048, 2048, 32ull, "p-less typical_exclude later hops keep argmax V=2048");
    failures += p_less_chain_column_local_support_case(
        2048, 2048, 32ull, "p-less chain samples each verify column's support V=2048");
    failures += p_less_chain_column_local_support_case(
        248320, 248077, 4ull, "DFlash2 p-less chain samples each verify column's support");
    failures += p_less_chain_later_hops_sample_target(
        64, 64, "p-less chain later-hop target distribution V=64");
    failures += p_less_chain_later_hops_sample_target(
        64, 64, "p-less bonus target distribution V=64", true);
    failures += batched_selector_row_isolation_case();
    return failures;
}

// Tree-verify routes. The qwen3.8-27b DFlash2 flow verifies chains only, so these are outside the
// `--sanitizer` scope.
int run_tree_route_cases() {
    int failures = 0;
    const std::size_t tree12 =
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(257, 12, 12, 1, 1);
    if (tree12 == 0 || tree12 != ops::sampling_workspace_capacity_bytes(257, 12, 12) ||
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(257, 12, 12, 1, 2) !=
            2 * tree12 ||
        ops::speculative_accept_tree_drafts_workspace_capacity_bytes(64, 4, 4, 1, 1) != 0) {
        std::cerr << "speculative tree accept workspace did not close over packed width\n";
        ++failures;
    }
    failures += expect_invalid_argument(
        [&] {
            return ops::speculative_accept_tree_drafts_workspace_capacity_bytes(257, 1, 12, 1, 1);
        },
        "speculative tree accept workspace accepted W<2");
    failures += greedy_tree_extent_case(7, 1);
    failures += greedy_tree_extent_case(0, 0);
    failures += greedy_tree_second_child_case(64);
    failures += greedy_tree_second_child_case(257);
    failures += tree_sampling_membership_cases(64);
    failures += tree_sampling_membership_cases(257);
    failures += tree_sampling_presence_overlay_case(64);
    failures += tree_sampling_presence_overlay_case(257);
    failures += p_less_tree_membership_cases(64);
    failures += p_less_tree_membership_cases(257);
    failures += p_less_dflash2_product_tree_multiblock_case();
    failures +=
        p_less_tree_batch_row_isolation_case(257, 257, "p-less tree B=2 row isolation V=257");
    failures += p_less_tree_batch_row_isolation_case(248320, 248077,
                                                     "DFlash2 p-less tree B=2 row isolation");
    failures += p_less_tree_batch_flat_support_isolation_case(
        257, 257, 48ull, "p-less tree B=2 flat-support isolation V=257");
    failures += p_less_tree_batch_flat_support_isolation_case(
        248320, 248077, 8ull, "DFlash2 p-less tree B=2 flat-support isolation");
    failures += p_less_typical_exclude_tree_hop0_matches_sample(
        64, 64, 8ull, "p-less tree hop 0 typical_exclude matches sample() V=64");
    failures += p_less_typical_exclude_tree_hop0_matches_sample(
        2048, 2048, 8ull, "p-less tree hop 0 typical_exclude matches sample() V=2048");
    failures += p_less_sample_matches_tree_correction_when_no_child(
        64, 64, "p-less tree correction matches sample() when no child V=64");
    failures += p_less_sample_matches_tree_correction_when_no_child(
        2048, 2048, "p-less tree correction matches sample() when no child V=2048");
    failures += p_less_tree_hop0_matches_sample_with_live_children(
        64, 64, 32ull, "p-less tree hop 0 matches sample() with live children V=64");
    failures += p_less_tree_hop0_matches_sample_with_live_children(
        2048, 2048, 24ull, "p-less tree hop 0 matches sample() with live children V=2048");
    failures += p_less_tree_hop0_matches_sample_with_live_children(
        248320, 248077, 8ull, "DFlash2 p-less tree hop 0 matches sample() with live children");
    failures += p_less_tree_support_spans_tiles_case(
        2048, 2048, 24ull, "p-less tree hop 0 draws from every support tile V=2048");
    failures += p_less_tree_support_spans_tiles_case(
        248320, 248077, 8ull, "DFlash2 p-less tree hop 0 draws from every support tile");
    failures += p_less_tree_valid_columns_hides_later_children(
        64, 64, "p-less tree valid_columns hides later packed children V=64");
    failures += p_less_tree_valid_columns_hides_later_children(
        2048, 2048, "p-less tree valid_columns hides later packed children V=2048");
    failures += p_less_tree_column_local_support_case(
        2048, 2048, 32ull, "p-less tree W=12 samples each packed column's support V=2048");
    failures += p_less_tree_column_local_support_case(
        248320, 248077, 4ull, "DFlash2 p-less tree W=12 samples each packed column's support");
    failures += p_less_tree_later_hops_sample_target(
        64, 64, "p-less tree later-hop target distribution V=64");
    failures += p_less_tree_dirty_workspace_replay_case(
        2048, 2048, "p-less tree W=12 dirty-workspace replay V=2048");
    failures += p_less_tree_dirty_workspace_replay_case(
        248320, 248077, "DFlash2 p-less tree W=12 dirty-workspace replay");
    return failures;
}

// Distribution criteria over tens of thousands of rounds. They re-run the routes above, so they
// add statistical evidence and no kernel coverage.
int run_statistical_cases() {
    int failures = 0;
    failures += p_less_sampled_draft_preserves_target_distribution(64, 64, 0.0f);
    failures += p_less_sampled_draft_preserves_target_distribution(64, 64, 1.0f);
    failures += p_less_sampled_draft_preserves_target_distribution(248320, 248077, 0.0f);
    // Both verify routes: single-block (small vocabulary) and multi-block finalize (product V).
    failures += p_less_block_verification_case(64, 64, false);
    failures += p_less_block_verification_case(64, 64, true);
    failures += p_less_block_verification_case(248320, 248077, false);
    failures += p_less_block_verification_case(248320, 248077, true);
    failures += p_less_tree_later_hops_sample_target(
        248320, 248077, "p-less tree later-hop target distribution real vocabulary");
    failures += p_less_chain_later_hops_sample_target(
        248320, 248077, "p-less chain later-hop target distribution real vocabulary");
    failures += p_less_chain_later_hops_sample_target(
        248320, 248077, "p-less bonus target distribution real vocabulary", true);
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }

    int failures = run_route_cases();
    if (!ninfer::test::sanitizer_scope(argc, argv)) {
        failures += run_tree_route_cases();
        failures += run_statistical_cases();
    }

    if (failures != 0) {
        std::cerr << "speculative_round failures=" << failures << '\n';
        return 1;
    }
    std::cout << "speculative_round: PASS\n";
    return 0;
}
