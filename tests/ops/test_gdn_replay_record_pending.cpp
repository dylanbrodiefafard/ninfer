// gated_delta_net_replay_record_pending and the gdn_replay_fold state parts at the registered
// all-layer geometries of Qwen3.8-Flash-Next (36 layers, D128, Hq 16, Hv 48, 10240 convolution
// channels) and Qwen4-35B-A3B (30 layers, D128, Hq 16, Hv 32, 8192 convolution channels).
//
// Exact contract: for every row, the folded FP32 state equals gdn_replay_fold's Recurrence part
// over the same pending records, and every record and out bit equals gated_delta_net_replay_record
// run on that folded pool; Convolution then Recurrence equals one Complete fold byte for byte.
// Numerical contract: an independent sequential FP64 recurrence from the represented BF16 q/k/v
// and FP32 g/beta checks the folded state and every provisional readout of sampled DV rows.
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_replay.h"

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kQkHeads   = 16;
constexpr std::int32_t kDim       = 128;
constexpr std::int32_t kCapacity  = 12;
constexpr std::int32_t kBankWidth = 8;
constexpr double kScale           = 0.08838834764831845;
constexpr std::size_t kKeyColumn  = std::size_t{kQkHeads} * kDim;

// One registered all-layer geometry: GDN layers, value heads and convolution channels.
template <std::int32_t Layers, std::int32_t ValueHeads, std::int32_t Conv>
struct Profile {
    static constexpr std::int32_t kLayers     = Layers;
    static constexpr std::int32_t kValueHeads = ValueHeads;
    static constexpr std::int32_t kConv       = Conv;
    static constexpr std::size_t kStateElems  = std::size_t{kValueHeads} * kDim * kDim;
    static constexpr std::size_t kValueColumn = std::size_t{kValueHeads} * kDim;
    static constexpr std::size_t kGateColumn  = std::size_t{kValueHeads} * 2;
    static constexpr std::size_t kBankColumns = std::size_t{kLayers} * kCapacity * kBankWidth;
};

using FlashNextProfile = Profile<36, 48, 10240>;
using Qwen4Profile     = Profile<30, 32, 8192>;

std::uint32_t mix(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    return value ^ (value >> 16);
}

float sample(std::size_t index, std::uint32_t seed) {
    return static_cast<float>(
               static_cast<int>(mix(static_cast<std::uint32_t>(index) ^ seed) % 511U) - 255) /
           256.0F;
}

std::vector<std::uint16_t> bf16_values(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> values(count);
    for (std::size_t i = 0; i < count; ++i) { values[i] = f32_to_bf16(sample(i, seed)); }
    return values;
}

float decay_value(std::size_t index, std::uint32_t seed) {
    return -0.15F + 0.12F * sample(index, seed);
}

float beta_value(std::size_t index, std::uint32_t seed) {
    return 0.5F + 0.45F * sample(index, seed ^ 0x5a5aU);
}

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
    return from_device<T>(device, count);
}

Tensor bf16(void* data, std::initializer_list<std::int32_t> shape) {
    return {data, DType::BF16, shape};
}

// Pending bank at capacity width with a separate conv plane for the Complete/part comparison.
template <class P>
struct Bank {
    DeviceBuffer key{P::kBankColumns * kKeyColumn * sizeof(std::uint16_t)};
    DeviceBuffer value{P::kBankColumns * P::kValueColumn * sizeof(std::uint16_t)};
    DeviceBuffer gate{P::kBankColumns * P::kGateColumn * sizeof(float)};
    DeviceBuffer conv{P::kBankColumns * P::kConv * sizeof(std::uint16_t)};

    [[nodiscard]] GdnReplayRecords view(std::int32_t width, bool with_conv) const {
        GdnReplayRecords records;
        const std::int32_t outer = P::kLayers * kCapacity;
        records.spec             = {P::kLayers, kCapacity,      width, P::kConv,
                                    kQkHeads,   P::kValueHeads, kDim,  kDim};
        records.key              = Tensor(key.p, DType::BF16, {kDim, kQkHeads, width, outer});
        records.value = Tensor(value.p, DType::BF16, {kDim, P::kValueHeads, width, outer});
        records.gate  = Tensor(gate.p, DType::FP32, {2, P::kValueHeads, width, outer});
        if (with_conv) { records.conv = Tensor(conv.p, DType::BF16, {P::kConv, width, outer}); }
        return records;
    }
};

template <class P>
struct Pool {
    std::int32_t slots;
    DeviceBuffer recurrent;
    DeviceBuffer conv;

    explicit Pool(std::int32_t slot_count)
        : slots(slot_count), recurrent(P::kLayers * P::kStateElems * slot_count * sizeof(float)),
          conv(std::size_t{P::kLayers} * P::kConv * 3 * slot_count * sizeof(std::uint16_t)) {}

    [[nodiscard]] LinearAttentionStateAllLayersView view() const {
        return {Tensor(conv.p, DType::BF16, {P::kConv, 3, slots}),
                Tensor(recurrent.p, DType::FP32, {kDim, kDim, P::kValueHeads, slots}),
                static_cast<std::int64_t>(P::kConv) * 3 * slots * 2,
                static_cast<std::int64_t>(P::kStateElems) * slots * 4,
                {P::kLayers, P::kConv, 3, P::kValueHeads, kDim, kDim, slots, DType::BF16}};
    }

    [[nodiscard]] Tensor layer(std::int32_t index) const {
        return {static_cast<float*>(recurrent.p) + index * P::kStateElems * slots,
                DType::FP32,
                {kDim, kDim, P::kValueHeads, slots}};
    }
};

struct Error {
    double squared = 0.0, reference = 0.0, maximum = 0.0, scale = 0.0;

    void observe(double actual, double expected) {
        const double delta = std::isfinite(actual) ? std::abs(actual - expected) : 1.0e30;
        squared += delta * delta;
        reference += expected * expected;
        maximum = std::max(maximum, delta);
        scale   = std::max(scale, std::abs(expected));
    }

    [[nodiscard]] int check(const char* label, double relative, double gross) const {
        const double ratio = std::sqrt(squared / std::max(reference, 1.0e-300));
        if (ratio <= relative && maximum <= gross * scale) { return 0; }
        std::cerr << label << ": normalized RMS " << ratio << " max " << maximum << " scale "
                  << scale << '\n';
        return 1;
    }
};

// Sequential FP64 recurrence of one DV row of one value head from the represented inputs.
struct RowOracle {
    std::array<double, kDim> state{};

    static std::array<double, kDim> normalize(const std::uint16_t* data) {
        std::array<double, kDim> result{};
        double norm = 1.0e-6;
        for (int i = 0; i < kDim; ++i) {
            result[static_cast<std::size_t>(i)] = bf16_to_f32(data[i]);
            norm += result[static_cast<std::size_t>(i)] * result[static_cast<std::size_t>(i)];
        }
        for (double& x : result) { x /= std::sqrt(norm); }
        return result;
    }

    void apply(const std::uint16_t* key, std::uint16_t value, float g, float beta) {
        const auto k = normalize(key);
        double dot   = 0.0;
        for (int i = 0; i < kDim; ++i) {
            dot += state[static_cast<std::size_t>(i)] * k[static_cast<std::size_t>(i)];
        }
        const double alpha = std::exp(static_cast<double>(g));
        const double delta = beta * (bf16_to_f32(value) - alpha * dot);
        for (int i = 0; i < kDim; ++i) {
            state[static_cast<std::size_t>(i)] =
                alpha * state[static_cast<std::size_t>(i)] + delta * k[static_cast<std::size_t>(i)];
        }
    }

    [[nodiscard]] double read(const std::uint16_t* query) const {
        const auto q = normalize(query);
        double dot   = 0.0;
        for (int i = 0; i < kDim; ++i) {
            dot += state[static_cast<std::size_t>(i)] * q[static_cast<std::size_t>(i)];
        }
        return dot * kScale;
    }
};

struct Case {
    std::int32_t rows;
    std::int32_t width;
    std::int32_t old_width;
    bool split;
    bool masked;
    std::vector<std::int32_t> counts; // pending prefix of current row b, in [0, old_width]
    std::uint32_t seed;
};

// Current row b uses slot slots[b] and the pending bank row record_rows[b]; both permute rows.
template <class P>
int run_case(const Case& c) {
    const std::int32_t rows  = c.rows;
    const std::int32_t width = c.width;
    const std::int32_t slots = rows + 2;
    std::vector<std::int32_t> slot_of(static_cast<std::size_t>(rows));
    std::vector<std::int32_t> record_row(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) {
        slot_of[static_cast<std::size_t>(b)]    = rows - b;
        record_row[static_cast<std::size_t>(b)] = (b + rows / 2) % rows;
    }
    std::vector<std::int32_t> valid(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) {
        valid[static_cast<std::size_t>(b)] = c.masked ? std::max(1, width - b % 3) : width;
    }

    // Pending bank: every capacity row at the round's old width, random raw records.
    Bank<P> bank;
    const std::size_t old_columns = std::size_t{P::kLayers} * kCapacity * c.old_width;
    const auto bank_key           = bf16_values(old_columns * kKeyColumn, c.seed ^ 0x1001U);
    const auto bank_value         = bf16_values(old_columns * P::kValueColumn, c.seed ^ 0x1002U);
    const auto bank_conv          = bf16_values(old_columns * P::kConv, c.seed ^ 0x1003U);
    std::vector<float> bank_gate(old_columns * P::kGateColumn);
    for (std::size_t i = 0; i < old_columns * P::kValueHeads; ++i) {
        bank_gate[2 * i]     = decay_value(i, c.seed ^ 0x1004U);
        bank_gate[2 * i + 1] = beta_value(i, c.seed ^ 0x1004U);
    }
    cuda_check(cudaMemcpy(bank.key.p, bank_key.data(), bank_key.size() * 2, cudaMemcpyHostToDevice),
               "upload keys");
    cuda_check(
        cudaMemcpy(bank.value.p, bank_value.data(), bank_value.size() * 2, cudaMemcpyHostToDevice),
        "upload values");
    cuda_check(
        cudaMemcpy(bank.conv.p, bank_conv.data(), bank_conv.size() * 2, cudaMemcpyHostToDevice),
        "upload conv");
    cuda_check(
        cudaMemcpy(bank.gate.p, bank_gate.data(), bank_gate.size() * 4, cudaMemcpyHostToDevice),
        "upload gates");

    // Current inputs, all layers.
    const std::size_t columns = std::size_t{P::kLayers} * rows * width;
    const auto q_host         = bf16_values(columns * kKeyColumn, c.seed ^ 0x2001U);
    const auto k_host         = bf16_values(columns * kKeyColumn, c.seed ^ 0x2002U);
    const auto v_host         = bf16_values(columns * P::kValueColumn, c.seed ^ 0x2003U);
    std::vector<float> g_host(columns * P::kValueHeads), beta_host(columns * P::kValueHeads);
    for (std::size_t i = 0; i < g_host.size(); ++i) {
        g_host[i]    = decay_value(i, c.seed ^ 0x2004U);
        beta_host[i] = beta_value(i, c.seed ^ 0x2004U);
    }
    const DeviceBuffer q            = to_device(q_host);
    const DeviceBuffer k            = to_device(k_host);
    const DeviceBuffer v            = to_device(v_host);
    const DeviceBuffer g            = to_device(g_host);
    const DeviceBuffer bet          = to_device(beta_host);
    const DeviceBuffer valid_device = to_device(valid);
    const DeviceBuffer slot_device  = to_device(slot_of);
    std::vector<std::int32_t> descriptors(static_cast<std::size_t>(4 * rows));
    // record_row permutes [0, rows), so fold row r is the bank row of exactly one current row.
    std::vector<ops::GdnReplayFoldRow> fold(static_cast<std::size_t>(rows));
    for (std::int32_t b = 0; b < rows; ++b) {
        const auto index                                  = static_cast<std::size_t>(b);
        descriptors[4 * index + 0]                        = record_row[index];
        descriptors[4 * index + 1]                        = c.counts[index];
        descriptors[4 * index + 2]                        = c.old_width;
        fold[static_cast<std::size_t>(record_row[index])] = {.linear_state_slot = slot_of[index],
                                                             .commit_columns    = c.counts[index],
                                                             .path_length       = -1};
    }
    const DeviceBuffer descriptor_device = to_device(descriptors);

    Pool<P> base(slots);
    Pool<P> fused(slots);
    Pool<P> parts(slots);
    Pool<P> complete(slots);
    const std::size_t layer_elements = P::kStateElems * static_cast<std::size_t>(slots);
    const auto initial_state         = [&](std::int32_t layer, std::size_t index) {
        return 0.14F *
               sample(index + static_cast<std::size_t>(layer) * layer_elements, c.seed ^ 0x3001U);
    };
    std::vector<float> initial(layer_elements);
    for (std::int32_t layer = 0; layer < P::kLayers; ++layer) {
        for (std::size_t i = 0; i < initial.size(); ++i) { initial[i] = initial_state(layer, i); }
        for (const Pool<P>* pool : {&base, &fused, &parts, &complete}) {
            cuda_check(cudaMemcpy(pool->layer(layer).data, initial.data(), initial.size() * 4,
                                  cudaMemcpyHostToDevice),
                       "upload state");
        }
    }
    const auto conv_history =
        bf16_values(std::size_t{P::kLayers} * P::kConv * 3 * base.slots, c.seed ^ 0x3002U);
    for (const Pool<P>* pool : {&base, &fused, &parts, &complete}) {
        cuda_check(cudaMemcpy(pool->conv.p, conv_history.data(), conv_history.size() * 2,
                              cudaMemcpyHostToDevice),
                   "upload conv history");
    }

    const std::size_t layer_columns = static_cast<std::size_t>(rows) * width;
    DeviceBuffer base_out(columns * P::kValueColumn * 2), fused_out(columns * P::kValueColumn * 2);
    DeviceBuffer base_key(columns * kKeyColumn * 2), fused_key(columns * kKeyColumn * 2);
    DeviceBuffer base_value(columns * P::kValueColumn * 2),
        fused_value(columns * P::kValueColumn * 2);
    DeviceBuffer base_gate(columns * P::kGateColumn * 4), fused_gate(columns * P::kGateColumn * 4);
    for (const DeviceBuffer* buffer :
         {&base_key, &fused_key, &base_value, &fused_value, &base_gate, &fused_gate}) {
        cuda_check(cudaMemset(buffer->p, 0, buffer->bytes), "clear records");
    }

    const auto fold_span = std::span<const ops::GdnReplayFoldRow>(fold);
    ops::gdn_replay_fold(bank.view(c.old_width, false), base.view(), fold_span, nullptr,
                         ops::GdnReplayFoldPart::Recurrence);
    const std::int32_t chunk = c.split ? rows / 2 : rows;
    const auto at            = [](const DeviceBuffer& buffer, std::size_t elements,
                                  std::size_t element_bytes) {
        return static_cast<std::byte*>(buffer.p) + elements * element_bytes;
    };
    for (std::int32_t layer = 0; layer < P::kLayers; ++layer) {
        for (std::int32_t first = 0; first < rows; first += chunk) {
            const std::size_t col = static_cast<std::size_t>(layer) * layer_columns +
                                    static_cast<std::size_t>(first) * width;
            const Tensor q_t = bf16(at(q, col * kKeyColumn, 2), {kDim, kQkHeads, width, chunk});
            const Tensor k_t = bf16(at(k, col * kKeyColumn, 2), {kDim, kQkHeads, width, chunk});
            const Tensor v_t =
                bf16(at(v, col * P::kValueColumn, 2), {kDim, P::kValueHeads, width, chunk});
            const Tensor g_t(at(g, col * P::kValueHeads, 4), DType::FP32,
                             {P::kValueHeads, width, chunk});
            const Tensor b_t(at(bet, col * P::kValueHeads, 4), DType::FP32,
                             {P::kValueHeads, width, chunk});
            const Tensor valid_t =
                c.masked ? Tensor(at(valid_device, first, 4), DType::I32, {chunk}) : Tensor();
            const Tensor slot_t(at(slot_device, first, 4), DType::I32, {chunk});
            for (const bool candidate : {false, true}) {
                Tensor key_r = bf16(at(candidate ? fused_key : base_key, col * kKeyColumn, 2),
                                    {kDim, kQkHeads, width, chunk});
                Tensor value_r =
                    bf16(at(candidate ? fused_value : base_value, col * P::kValueColumn, 2),
                         {kDim, P::kValueHeads, width, chunk});
                Tensor gate_r(at(candidate ? fused_gate : base_gate, col * P::kGateColumn, 4),
                              DType::FP32, {2, P::kValueHeads, width, chunk});
                Tensor out = bf16(at(candidate ? fused_out : base_out, col * P::kValueColumn, 2),
                                  {kDim, P::kValueHeads, width, chunk});
                if (candidate) {
                    Tensor states = fused.layer(layer);
                    const ops::GdnPendingFold pending{
                        .records = bank.view(kBankWidth, false),
                        .layer   = layer,
                        .rows =
                            Tensor(at(descriptor_device, 4 * static_cast<std::size_t>(first), 4),
                                   DType::I32, {4, chunk})};
                    ops::gated_delta_net_replay_record_pending(
                        q_t, k_t, v_t, g_t, b_t, static_cast<float>(kScale), states, valid_t,
                        slot_t, key_r, value_r, gate_r, out, pending, nullptr);
                } else {
                    ops::gated_delta_net_replay_record(
                        q_t, k_t, v_t, g_t, b_t, static_cast<float>(kScale), base.layer(layer),
                        valid_t, slot_t, key_r, value_r, gate_r, out, nullptr);
                }
            }
        }
    }
    // Convolution then Recurrence (parts), Recurrence then Convolution (base) and one Complete
    // fold must leave the same bytes.
    ops::gdn_replay_fold(bank.view(c.old_width, true), parts.view(), fold_span, nullptr,
                         ops::GdnReplayFoldPart::Convolution);
    ops::gdn_replay_fold(bank.view(c.old_width, false), parts.view(), fold_span, nullptr,
                         ops::GdnReplayFoldPart::Recurrence);
    ops::gdn_replay_fold(bank.view(c.old_width, true), base.view(), fold_span, nullptr,
                         ops::GdnReplayFoldPart::Convolution);
    ops::gdn_replay_fold(bank.view(c.old_width, true), complete.view(), fold_span, nullptr,
                         ops::GdnReplayFoldPart::Complete);
    cuda_synchronize();

    int failures           = 0;
    const std::string name = "Hv" + std::to_string(P::kValueHeads) + " C" + std::to_string(rows) +
                             " W" + std::to_string(width) + " old W" + std::to_string(c.old_width) +
                             (c.split ? " split" : "");
    failures += verify_exact((name + " key records").c_str(),
                             download<std::uint16_t>(fused_key.p, columns * kKeyColumn),
                             download<std::uint16_t>(base_key.p, columns * kKeyColumn));
    failures += verify_exact((name + " value records").c_str(),
                             download<std::uint16_t>(fused_value.p, columns * P::kValueColumn),
                             download<std::uint16_t>(base_value.p, columns * P::kValueColumn));
    failures += verify_exact((name + " gate records").c_str(),
                             download<std::uint32_t>(fused_gate.p, columns * P::kGateColumn),
                             download<std::uint32_t>(base_gate.p, columns * P::kGateColumn));
    const auto out = download<std::uint16_t>(fused_out.p, columns * P::kValueColumn);
    failures += verify_exact((name + " out").c_str(), out,
                             download<std::uint16_t>(base_out.p, columns * P::kValueColumn));
    const std::size_t conv_elements = std::size_t{P::kLayers} * P::kConv * 3 * base.slots;
    failures += verify_exact((name + " parts conv history").c_str(),
                             download<std::uint16_t>(parts.conv.p, conv_elements),
                             download<std::uint16_t>(base.conv.p, conv_elements));
    failures += verify_exact((name + " Complete conv history").c_str(),
                             download<std::uint16_t>(complete.conv.p, conv_elements),
                             download<std::uint16_t>(parts.conv.p, conv_elements));
    failures += verify_exact((name + " pending Op leaves conv history").c_str(),
                             download<std::uint16_t>(fused.conv.p, conv_elements), conv_history);

    Error state_error, out_error;
    for (std::int32_t layer = 0; layer < P::kLayers; ++layer) {
        const auto folded        = download<float>(fused.layer(layer).data, layer_elements);
        const auto expected_bits = download<std::uint32_t>(base.layer(layer).data, layer_elements);
        failures += verify_exact((name + " folded FP32 state").c_str(),
                                 download<std::uint32_t>(fused.layer(layer).data, layer_elements),
                                 expected_bits);
        failures += verify_exact((name + " parts FP32 state").c_str(),
                                 download<std::uint32_t>(parts.layer(layer).data, layer_elements),
                                 expected_bits);
        failures += verify_exact(
            (name + " Complete FP32 state").c_str(),
            download<std::uint32_t>(complete.layer(layer).data, layer_elements), expected_bits);
        for (std::int32_t b = 0; b < rows; ++b) {
            const auto row  = static_cast<std::size_t>(b);
            const auto slot = static_cast<std::size_t>(slot_of[row]);
            for (std::int32_t head = 0; head < P::kValueHeads; ++head) {
                const std::int32_t kh = head / (P::kValueHeads / kQkHeads);
                for (const std::int32_t dv : {0, (13 * head + 7 * b + layer) % kDim, kDim - 1}) {
                    RowOracle oracle;
                    const std::size_t base_index =
                        ((slot * P::kValueHeads + static_cast<std::size_t>(head)) * kDim +
                         static_cast<std::size_t>(dv)) *
                        kDim;
                    for (std::int32_t d = 0; d < kDim; ++d) {
                        oracle.state[static_cast<std::size_t>(d)] =
                            initial_state(layer, base_index + static_cast<std::size_t>(d));
                    }
                    for (std::int32_t t = 0; t < c.counts[row]; ++t) {
                        const std::size_t column =
                            (static_cast<std::size_t>(layer) * kCapacity + record_row[row]) *
                                c.old_width +
                            static_cast<std::size_t>(t);
                        const std::size_t gate =
                            column * P::kValueHeads + static_cast<std::size_t>(head);
                        oracle.apply(bank_key.data() + (column * kQkHeads + kh) * kDim,
                                     bank_value[gate * kDim + static_cast<std::size_t>(dv)],
                                     bank_gate[2 * gate], bank_gate[2 * gate + 1]);
                    }
                    for (std::int32_t d = 0; d < kDim; ++d) {
                        state_error.observe(folded[base_index + static_cast<std::size_t>(d)],
                                            oracle.state[static_cast<std::size_t>(d)]);
                    }
                    for (std::int32_t t = 0; t < width; ++t) {
                        const std::size_t column = static_cast<std::size_t>(layer) * layer_columns +
                                                   row * width + static_cast<std::size_t>(t);
                        const std::size_t h =
                            column * P::kValueHeads + static_cast<std::size_t>(head);
                        const std::size_t qk = (column * kQkHeads + kh) * kDim;
                        const double got =
                            bf16_to_f32(out[h * kDim + static_cast<std::size_t>(dv)]);
                        if (t >= valid[row]) {
                            if (got != 0.0) {
                                std::cerr << name << ": nonzero masked readout\n";
                                ++failures;
                            }
                            continue;
                        }
                        oracle.apply(k_host.data() + qk,
                                     v_host[h * kDim + static_cast<std::size_t>(dv)], g_host[h],
                                     beta_host[h]);
                        out_error.observe(got, oracle.read(q_host.data() + qk));
                    }
                }
            }
        }
    }
    failures += state_error.check((name + " FP32 state oracle").c_str(), 2.0e-6, 1.0e-5);
    failures += out_error.check((name + " BF16 readout oracle").c_str(), 4.0e-3, 8.0e-3);
    std::cout << (failures == 0 ? "PASS " : "FAIL ") << name << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }
    int failures = 0;
    // Width-one current and pending rounds (K0 on both sides).
    failures += run_case<FlashNextProfile>({1, 1, 1, false, true, {1}, 0x11U});
    // Old width wider than current, a zero-prefix row and a split batch.
    failures += run_case<FlashNextProfile>({4, 3, 6, true, true, {0, 6, 3, 1}, 0x22U});
    // Old width narrower than current, dense rows.
    failures += run_case<FlashNextProfile>({6, 5, 2, false, false, {2, 1, 0, 2, 1, 2}, 0x33U});
    failures += run_case<FlashNextProfile>({8, 4, 4, true, true, {2, 1, 3, 4, 0, 2, 1, 3}, 0x44U});
    failures += run_case<FlashNextProfile>(
        {12, 3, 3, true, true, {2, 1, 3, 3, 0, 1, 2, 3, 1, 2, 3, 1}, 0x55U});
    failures += run_case<Qwen4Profile>({1, 1, 1, false, true, {1}, 0x66U});
    failures += run_case<Qwen4Profile>({4, 3, 6, true, true, {0, 6, 3, 1}, 0x77U});
    failures +=
        run_case<Qwen4Profile>({12, 8, 8, true, true, {8, 1, 3, 4, 0, 2, 7, 3, 1, 2, 5, 6}, 0x88U});
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated_delta_net_replay_record_pending\n";
    return failures == 0 ? 0 : 1;
}
