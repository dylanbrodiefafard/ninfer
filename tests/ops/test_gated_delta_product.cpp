// Qualification of gated_delta_product, gated_delta_product_snapshot, gated_delta_product_batch
// and gated_delta_product_fold against one independent FP64 evaluation of the complete recurrence
// (ninfer/ops/gated_delta_product.h). The fold is also compared bit for bit with the snapshot
// form's state after the same column, the exactness speculative verification relies on.

#include "ninfer/ops/gated_delta_product.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <array>
#include <iostream>
#include <span>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kKey       = ops::kGdpKeyDim;
constexpr int kValue     = ops::kGdpValueDim;
constexpr int kUpdates   = ops::kGdpUpdates;
constexpr int kNanoHeads = 24;

// BF16 output: one round-to-nearest storage rounding (unit roundoff 2^-8 = 3.9e-3 of the value)
// over an FP32 recurrence whose own error is near 1e-7. Uniform rounding error gives a relative L2
// near 1.6e-3; the gross cap is one unit roundoff of the largest reference plus FP32 margin.
constexpr ReductionCriterion output_bf16_criterion() {
    return {/*relative_l2=*/3.0e-3, /*gross_absolute=*/1.0e-6,
            /*gross_relative_to_max_reference=*/4.1e-3};
}

// FP32 state: each update rounds a 128-term dot product and a rank-1 correction in FP32, and the
// decayed, normalized recurrence does not amplify earlier rounding; measured relative L2 stays
// near 1.2e-7 and maximum error near 2.5e-7 of the largest element through 300 tokens (900
// updates), so the limits keep about an order of magnitude of margin.
constexpr ReductionCriterion state_fp32_criterion() {
    return {/*relative_l2=*/1.5e-6, /*gross_absolute=*/1.0e-9,
            /*gross_relative_to_max_reference=*/3.0e-6};
}

// One sequence of `tokens` tokens over `heads` heads: the exact values its public tensors hold.
struct Sequence {
    int heads  = 0;
    int tokens = 0;
    std::vector<float> q;    // [128,H,T]
    std::vector<float> k;    // [128,3,H,T]
    std::vector<float> v;    // [64,3,H,T]
    std::vector<float> g;    // [H,T]
    std::vector<float> beta; // [3,H,T]
};

Sequence make_sequence(int heads, int tokens, std::uint32_t seed, float qk_magnitude = 1.0f) {
    Sequence s;
    s.heads                = heads;
    s.tokens               = tokens;
    const std::size_t rows = static_cast<std::size_t>(heads) * tokens;
    s.q.resize(rows * kKey);
    s.k.resize(rows * kUpdates * kKey);
    s.v.resize(rows * kUpdates * kValue);
    s.g.resize(rows);
    s.beta.resize(rows * kUpdates);
    fill_uniform(s.q, seed, -qk_magnitude, qk_magnitude);
    fill_uniform(s.k, seed + 1, -qk_magnitude, qk_magnitude);
    fill_uniform(s.v, seed + 2, -1.0f, 1.0f);
    // Decays across the trained range exp(g) in about [0.6, 1).
    fill_uniform(s.g, seed + 3, -0.5f, -0.001f);
    fill_uniform(s.beta, seed + 4, 0.05f, 0.99f);
    round_to_bf16(s.q);
    round_to_bf16(s.k);
    round_to_bf16(s.v);
    return s;
}

std::vector<float> make_states(int heads, int slots, std::uint32_t seed) {
    std::vector<float> states(static_cast<std::size_t>(kKey) * kValue * heads * slots);
    fill_uniform(states, seed, -0.05f, 0.05f);
    return states;
}

// The FP64 oracle: the recurrence of the contract from the represented values. `state` is one
// [128,64,H] state; it is advanced in place over tokens [first, first + count) of `s`, writing
// out [64,H,T] and, when `after_token` is set, calling it after every token.
template <typename AfterToken>
void reference(const Sequence& s, int first, int count, std::vector<double>& state,
               std::vector<double>& out, AfterToken&& after_token) {
    auto normalized = [](const float* x) {
        double sum = 0.0;
        for (int d = 0; d < kKey; ++d) { sum += static_cast<double>(x[d]) * x[d]; }
        const double inv = 1.0 / std::sqrt(sum + 1.0e-6);
        std::vector<double> n(kKey);
        for (int d = 0; d < kKey; ++d) { n[d] = x[d] * inv; }
        return n;
    };
    for (int t = first; t < first + count; ++t) {
        for (int h = 0; h < s.heads; ++h) {
            const std::size_t row = static_cast<std::size_t>(t) * s.heads + h;
            double* S             = state.data() + static_cast<std::size_t>(h) * kKey * kValue;
            const double decay    = std::exp(static_cast<double>(s.g[row]));
            for (int i = 0; i < kKey * kValue; ++i) { S[i] *= decay; }
            for (int j = 0; j < kUpdates; ++j) {
                const std::size_t update      = row * kUpdates + j;
                const std::vector<double> key = normalized(s.k.data() + update * kKey);
                const float* value            = s.v.data() + update * kValue;
                const double beta             = s.beta[update];
                for (int r = 0; r < kValue; ++r) {
                    double predicted = 0.0;
                    for (int c = 0; c < kKey; ++c) { predicted += S[r * kKey + c] * key[c]; }
                    const double delta = beta * (static_cast<double>(value[r]) - predicted);
                    for (int c = 0; c < kKey; ++c) { S[r * kKey + c] += delta * key[c]; }
                }
            }
            const std::vector<double> query = normalized(s.q.data() + row * kKey);
            for (int r = 0; r < kValue; ++r) {
                double read = 0.0;
                for (int c = 0; c < kKey; ++c) { read += S[r * kKey + c] * query[c]; }
                out[row * kValue + r] = read / std::sqrt(static_cast<double>(kKey));
            }
        }
        after_token(t);
    }
}

struct DeviceSequence {
    explicit DeviceSequence(const Sequence& s)
        : q(to_device_bf16(s.q)), k(to_device_bf16(s.k)), v(to_device_bf16(s.v)),
          g(to_device_f32(s.g)), beta(to_device_f32(s.beta)) {}

    DeviceBuffer q, k, v, g, beta;
};

// Views of a sequence's operands, columns [first, first + count) of `s`.
struct Views {
    Tensor q, k, v, g, beta;
};

Views views(const DeviceSequence& d, const Sequence& s, int first, int count) {
    const std::size_t row = static_cast<std::size_t>(first) * s.heads;
    auto* q               = static_cast<std::uint16_t*>(d.q.p) + row * kKey;
    auto* k               = static_cast<std::uint16_t*>(d.k.p) + row * kUpdates * kKey;
    auto* v               = static_cast<std::uint16_t*>(d.v.p) + row * kUpdates * kValue;
    auto* g               = static_cast<float*>(d.g.p) + row;
    auto* beta            = static_cast<float*>(d.beta.p) + row * kUpdates;
    return {Tensor(q, DType::BF16, {kKey, s.heads, count}),
            Tensor(k, DType::BF16, {kKey, kUpdates, s.heads, count}),
            Tensor(v, DType::BF16, {kValue, kUpdates, s.heads, count}),
            Tensor(g, DType::FP32, {s.heads, count}),
            Tensor(beta, DType::FP32, {kUpdates, s.heads, count})};
}

int verify_inputs_unchanged(const std::string& label, const Sequence& s, const DeviceSequence& d) {
    auto bits = [](const std::vector<float>& values) {
        std::vector<std::uint16_t> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) { out[i] = f32_to_bf16(values[i]); }
        return out;
    };
    int failures = 0;
    failures += verify_exact((label + " q unchanged").c_str(),
                             from_device<std::uint16_t>(d.q, s.q.size()), bits(s.q));
    failures += verify_exact((label + " k unchanged").c_str(),
                             from_device<std::uint16_t>(d.k, s.k.size()), bits(s.k));
    failures += verify_exact((label + " v unchanged").c_str(),
                             from_device<std::uint16_t>(d.v, s.v.size()), bits(s.v));
    failures +=
        verify_exact((label + " g unchanged").c_str(), from_device<float>(d.g, s.g.size()), s.g);
    failures += verify_exact((label + " beta unchanged").c_str(),
                             from_device<float>(d.beta, s.beta.size()), s.beta);
    return failures;
}

// The single-sequence form over `chunks` consecutive calls (one call when it has one element),
// in place or into a distinct state.
int sequence_case(const std::string& name, int heads, const std::vector<int>& chunks, bool distinct,
                  std::uint32_t seed, float qk_magnitude = 1.0f) {
    int tokens = 0;
    for (const int chunk : chunks) { tokens += chunk; }
    const Sequence s               = make_sequence(heads, tokens, seed, qk_magnitude);
    const std::vector<float> start = make_states(heads, 1, seed + 9);
    std::vector<double> ref_state(start.begin(), start.end());
    std::vector<double> ref_out(static_cast<std::size_t>(heads) * tokens * kValue);
    reference(s, 0, tokens, ref_state, ref_out, [](int) {});

    const DeviceSequence d(s);
    const std::size_t state_bytes = start.size() * sizeof(float);
    GuardedDeviceBuffer state_in(state_bytes);
    GuardedDeviceBuffer state_out(state_bytes);
    GuardedDeviceBuffer out(ref_out.size() * sizeof(std::uint16_t));
    state_in.copy_from_host(start.data(), state_bytes);
    state_out.fill(0xff);
    out.fill(0xff);
    Tensor in_tensor(state_in.data(), DType::FP32, {kKey, kValue, heads});
    Tensor out_state_tensor(state_out.data(), DType::FP32, {kKey, kValue, heads});

    int first = 0;
    for (const int chunk : chunks) {
        const Views x = views(d, s, first, chunk);
        Tensor out_tensor(static_cast<std::uint16_t*>(out.data()) +
                              static_cast<std::size_t>(first) * heads * kValue,
                          DType::BF16, {kValue, heads, chunk});
        if (distinct && first == 0) {
            ops::gated_delta_product(x.q, x.k, x.v, x.g, x.beta, in_tensor, out_state_tensor,
                                     out_tensor, nullptr);
        } else {
            Tensor& state = distinct ? out_state_tensor : in_tensor;
            ops::gated_delta_product(x.q, x.k, x.v, x.g, x.beta, state, out_tensor, nullptr);
        }
        first += chunk;
    }
    cuda_synchronize();

    int failures = 0;
    failures += verify_reduction(name + " out", from_device_bf16(out.data(), ref_out.size()),
                                 ref_out, output_bf16_criterion());
    const std::vector<float> final_state =
        from_device<float>(distinct ? state_out.data() : state_in.data(), start.size());
    failures += verify_reduction(name + " state",
                                 std::vector<double>(final_state.begin(), final_state.end()),
                                 ref_state, state_fp32_criterion());
    if (distinct) {
        failures += verify_exact((name + " state_in unchanged").c_str(),
                                 from_device<float>(state_in.data(), start.size()), start);
    }
    failures += state_in.verify_guards(name + " state_in");
    failures += state_out.verify_guards(name + " state_out");
    failures += out.verify_guards(name + " out");
    failures += verify_inputs_unchanged(name, s, d);
    return failures;
}

// Whether a snapshot case passes its two slot selectors as separate tensors or as one tensor (a
// decode round in which every lane advances its own slot in place).
enum class Selectors : std::uint8_t { Separate, Shared };

// The snapshot form: lane b runs its own `width`-token sequence from slot initial[b] and writes
// the state after column w to slot base[b] + w. Slots no lane writes must keep their contents.
int snapshot_case(const std::string& name, int heads, int width, const std::vector<int>& initial,
                  const std::vector<int>& base, int slots, std::uint32_t seed,
                  Selectors selectors = Selectors::Separate) {
    const int batch = static_cast<int>(initial.size());
    if (selectors == Selectors::Shared && base != initial) {
        throw std::logic_error(name + ": shared selectors need base == initial");
    }
    // The lanes' sequences are one packed sequence of width * batch columns.
    const Sequence s                = make_sequence(heads, width * batch, seed);
    const std::vector<float> start  = make_states(heads, slots, seed + 9);
    const std::size_t slot_elements = static_cast<std::size_t>(kKey) * kValue * heads;
    std::vector<double> ref_states(start.begin(), start.end());
    std::vector<double> ref_out(static_cast<std::size_t>(heads) * width * batch * kValue);
    for (int b = 0; b < batch; ++b) {
        std::vector<double> state(start.begin() + initial[b] * slot_elements,
                                  start.begin() + (initial[b] + 1) * slot_elements);
        reference(s, b * width, width, state, ref_out, [&](int t) {
            std::copy(state.begin(), state.end(),
                      ref_states.begin() + (base[b] + t - b * width) * slot_elements);
        });
    }

    const DeviceSequence d(s);
    GuardedDeviceBuffer states(start.size() * sizeof(float));
    GuardedDeviceBuffer out(ref_out.size() * sizeof(std::uint16_t));
    states.copy_from_host(start.data(), states.bytes());
    out.fill(0xff);
    const DeviceBuffer initial_device = to_device_i32(initial);
    const DeviceBuffer base_device    = to_device_i32(base);
    const Views x                     = views(d, s, 0, width * batch);
    const Tensor q(x.q.data, DType::BF16, {kKey, heads, width, batch});
    const Tensor g(x.g.data, DType::FP32, {heads, width, batch});
    Tensor states_tensor(states.data(), DType::FP32, {kKey, kValue, heads, slots});
    Tensor out_tensor(out.data(), DType::BF16, {kValue, heads, width, batch});
    const Tensor initial_tensor(initial_device.p, DType::I32, {batch});
    const Tensor base_tensor(base_device.p, DType::I32, {batch});
    ops::gated_delta_product_snapshot(q, x.k, x.v, g, x.beta, states_tensor, initial_tensor,
                                      selectors == Selectors::Shared ? initial_tensor : base_tensor,
                                      out_tensor, nullptr);
    cuda_synchronize();

    int failures = 0;
    failures += verify_reduction(name + " out", from_device_bf16(out.data(), ref_out.size()),
                                 ref_out, output_bf16_criterion());
    const std::vector<float> got = from_device<float>(states.data(), start.size());
    for (int slot = 0; slot < slots; ++slot) {
        const auto begin = static_cast<std::ptrdiff_t>(slot * slot_elements);
        const std::vector<float> got_slot(
            got.begin() + begin, got.begin() + begin + static_cast<std::ptrdiff_t>(slot_elements));
        bool written = false;
        for (int b = 0; b < batch; ++b) { written |= slot >= base[b] && slot < base[b] + width; }
        const std::string label = name + " slot " + std::to_string(slot);
        if (written) {
            const std::vector<double> got_values(got_slot.begin(), got_slot.end());
            const std::vector<double> ref_slot(ref_states.begin() + begin,
                                               ref_states.begin() + begin +
                                                   static_cast<std::ptrdiff_t>(slot_elements));
            failures += verify_reduction(label, got_values, ref_slot, state_fp32_criterion());
        } else {
            const std::vector<float> start_slot(start.begin() + begin,
                                                start.begin() + begin +
                                                    static_cast<std::ptrdiff_t>(slot_elements));
            failures += verify_exact((label + " untouched").c_str(), got_slot, start_slot);
        }
    }
    failures += states.verify_guards(name + " states");
    failures += out.verify_guards(name + " out");
    failures += verify_inputs_unchanged(name, s, d);
    return failures;
}

// One row of a batch/fold case: the state slot it starts from and folds into, and the leading
// columns the fold applies.
struct FoldCaseRow {
    int slot    = 0;
    int columns = 0;
};

// A verification round over `layers` GDP layers of an all-layer pool of `slots` slots: every layer
// runs gated_delta_product_batch over its records (each row of `width` columns from its slot),
// then one gated_delta_product_fold applies each row's leading columns. The batch outputs must
// equal the snapshot form's bit for bit and meet the oracle criterion; each folded slot must equal
// the snapshot form's state after column columns - 1 bit for bit and meet the oracle state
// criterion, and its window must hold the exact last three inputs; every other slot is untouched.
int batch_fold_case(const std::string& name, int layers, int width,
                    const std::vector<FoldCaseRow>& rows, int slots, std::uint32_t seed) {
    constexpr int kHeads    = kNanoHeads;
    constexpr int kChannels = 16896; // Nano's q|k|v convolution channels
    const int batch         = static_cast<int>(rows.size());
    const int columns       = width * batch;
    // One spare record row: a round packs its columns at the start of each layer.
    const int capacity = columns + width;

    LayoutBuilder builder;
    const LinearAttentionStatePoolSpec spec{.layers         = static_cast<std::uint32_t>(layers),
                                            .conv_channels  = kChannels,
                                            .conv_width     = 3,
                                            .value_heads    = kHeads,
                                            .value_head_dim = kValue,
                                            .key_head_dim   = kKey,
                                            .slot_count     = slots,
                                            .conv_dtype     = DType::BF16};
    const LinearAttentionStatePoolLayout layout = plan_linear_attention_state_pool(builder, spec);
    GuardedDeviceBuffer pool_memory(builder.finish(256));
    LinearAttentionStatePool pool(DeviceSpan{pool_memory.data(), pool_memory.bytes()}, layout);

    const std::size_t slot_elements   = static_cast<std::size_t>(kKey) * kValue * kHeads;
    const std::size_t window_elements = static_cast<std::size_t>(kChannels) * 3;
    std::vector<Sequence> sequences;
    std::vector<std::vector<float>> recurrent_start;
    std::vector<std::vector<float>> window_start;
    std::vector<std::vector<float>> inputs;
    for (int layer = 0; layer < layers; ++layer) {
        const auto layer_seed = seed + 97u * static_cast<std::uint32_t>(layer);
        sequences.push_back(make_sequence(kHeads, columns, layer_seed));
        recurrent_start.push_back(make_states(kHeads, slots, layer_seed + 11));
        std::vector<float> window(window_elements * slots);
        fill_uniform(window, layer_seed + 12, -1.0f, 1.0f);
        round_to_bf16(window);
        window_start.push_back(window);
        std::vector<float> x(static_cast<std::size_t>(kChannels) * columns);
        fill_uniform(x, layer_seed + 13, -1.0f, 1.0f);
        round_to_bf16(x);
        inputs.push_back(x);
        CUDA_CHECK(cudaMemcpy(pool.recurrent[layer].data, recurrent_start.back().data(),
                              recurrent_start.back().size() * sizeof(float),
                              cudaMemcpyHostToDevice));
        std::vector<std::uint16_t> window_bits(window.size());
        for (std::size_t i = 0; i < window.size(); ++i) { window_bits[i] = f32_to_bf16(window[i]); }
        CUDA_CHECK(cudaMemcpy(pool.conv[layer].data, window_bits.data(),
                              window_bits.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    }

    // The record planes, layer outermost, each layer's round at its first `columns` columns.
    const auto plane = [&](int rows_per_column, DType dtype) {
        return GuardedDeviceBuffer(static_cast<std::size_t>(rows_per_column) * capacity * layers *
                                   dtype_size(dtype));
    };
    GuardedDeviceBuffer input_plane = plane(kChannels, DType::BF16);
    GuardedDeviceBuffer key_plane   = plane(kKey * kUpdates * kHeads, DType::BF16);
    GuardedDeviceBuffer value_plane = plane(kValue * kUpdates * kHeads, DType::BF16);
    GuardedDeviceBuffer decay_plane = plane(kHeads, DType::FP32);
    GuardedDeviceBuffer beta_plane  = plane(kUpdates * kHeads, DType::FP32);
    const auto at = [&](GuardedDeviceBuffer& buffer, int rows_per_column, DType dtype, int layer) {
        return static_cast<std::byte*>(buffer.data()) +
               static_cast<std::size_t>(layer) * rows_per_column * capacity * dtype_size(dtype);
    };
    const auto upload_bf16 = [](void* destination, const std::vector<float>& values) {
        std::vector<std::uint16_t> bits(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
        CUDA_CHECK(cudaMemcpy(destination, bits.data(), bits.size() * sizeof(std::uint16_t),
                              cudaMemcpyHostToDevice));
    };
    const auto upload_f32 = [](void* destination, const std::vector<float>& values) {
        CUDA_CHECK(cudaMemcpy(destination, values.data(), values.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    };
    for (int layer = 0; layer < layers; ++layer) {
        const Sequence& s = sequences[static_cast<std::size_t>(layer)];
        upload_bf16(at(input_plane, kChannels, DType::BF16, layer),
                    inputs[static_cast<std::size_t>(layer)]);
        upload_bf16(at(key_plane, kKey * kUpdates * kHeads, DType::BF16, layer), s.k);
        upload_bf16(at(value_plane, kValue * kUpdates * kHeads, DType::BF16, layer), s.v);
        upload_f32(at(decay_plane, kHeads, DType::FP32, layer), s.g);
        upload_f32(at(beta_plane, kUpdates * kHeads, DType::FP32, layer), s.beta);
    }

    std::vector<int> initial;
    std::vector<int> bases;
    for (int b = 0; b < batch; ++b) {
        initial.push_back(rows[static_cast<std::size_t>(b)].slot);
        bases.push_back(slots + width * b); // the snapshot reference's scratch slots
    }
    const DeviceBuffer initial_device = to_device_i32(initial);
    const DeviceBuffer base_device    = to_device_i32(bases);
    const Tensor initial_tensor(initial_device.p, DType::I32, {batch});
    const Tensor base_tensor(base_device.p, DType::I32, {batch});

    int failures = 0;
    std::vector<std::vector<float>> snapshot_states;
    for (int layer = 0; layer < layers; ++layer) {
        const Sequence& s       = sequences[static_cast<std::size_t>(layer)];
        const std::string label = name + " layer " + std::to_string(layer);
        const DeviceSequence d(s);
        const Views x = views(d, s, 0, columns);
        const Tensor q(x.q.data, DType::BF16, {kKey, kHeads, width, batch});
        const Tensor k(at(key_plane, kKey * kUpdates * kHeads, DType::BF16, layer), DType::BF16,
                       {kKey, kUpdates, kHeads, columns});
        const Tensor v(at(value_plane, kValue * kUpdates * kHeads, DType::BF16, layer), DType::BF16,
                       {kValue, kUpdates, kHeads, columns});
        const Tensor g(at(decay_plane, kHeads, DType::FP32, layer), DType::FP32,
                       {kHeads, width, batch});
        const Tensor beta(at(beta_plane, kUpdates * kHeads, DType::FP32, layer), DType::FP32,
                          {kUpdates, kHeads, columns});
        GuardedDeviceBuffer out(static_cast<std::size_t>(kValue) * kHeads * columns * 2);
        out.fill(0xff);
        Tensor out_tensor(out.data(), DType::BF16, {kValue, kHeads, width, batch});
        ops::gated_delta_product_batch(q, k, v, g, beta, pool.recurrent[layer], initial_tensor,
                                       out_tensor, nullptr);

        // The snapshot reference over a copy of the layer's slots plus W B scratch slots.
        std::vector<float> reference_start(recurrent_start[static_cast<std::size_t>(layer)]);
        reference_start.resize(slot_elements * (slots + columns), 0.0f);
        GuardedDeviceBuffer reference_states(reference_start.size() * sizeof(float));
        reference_states.copy_from_host(reference_start.data(), reference_states.bytes());
        GuardedDeviceBuffer reference_out(out.bytes());
        Tensor reference_states_tensor(reference_states.data(), DType::FP32,
                                       {kKey, kValue, kHeads, slots + columns});
        Tensor reference_out_tensor(reference_out.data(), DType::BF16,
                                    {kValue, kHeads, width, batch});
        ops::gated_delta_product_snapshot(x.q.view({kKey, kHeads, width, batch}), x.k, x.v,
                                          x.g.view({kHeads, width, batch}), x.beta,
                                          reference_states_tensor, initial_tensor, base_tensor,
                                          reference_out_tensor, nullptr);
        cuda_synchronize();
        snapshot_states.push_back(
            from_device<float>(reference_states.data(), reference_start.size()));

        std::vector<double> oracle_out(static_cast<std::size_t>(kValue) * kHeads * columns);
        for (int b = 0; b < batch; ++b) {
            const auto first = recurrent_start[static_cast<std::size_t>(layer)].begin() +
                               static_cast<std::ptrdiff_t>(initial[b] * slot_elements);
            std::vector<double> state(first, first + static_cast<std::ptrdiff_t>(slot_elements));
            reference(s, b * width, width, state, oracle_out, [](int) {});
        }
        const std::vector<double> got = from_device_bf16(out.data(), oracle_out.size());
        failures +=
            verify_reduction(label + " batch out", got, oracle_out, output_bf16_criterion());
        failures += verify_exact((label + " batch out equals snapshot").c_str(), got,
                                 from_device_bf16(reference_out.data(), oracle_out.size()));
        failures += out.verify_guards(label + " batch out");
    }
    // The batch Op publishes nothing.
    for (int layer = 0; layer < layers; ++layer) {
        failures +=
            verify_exact((name + " layer " + std::to_string(layer) + " batch keeps state").c_str(),
                         from_device<float>(pool.recurrent[layer].data, slot_elements * slots),
                         recurrent_start[static_cast<std::size_t>(layer)]);
    }

    std::vector<ops::GdpFoldRow> fold_rows;
    fold_rows.reserve(rows.size());
    for (int b = 0; b < batch; ++b) {
        fold_rows.push_back({.state_slot = rows[static_cast<std::size_t>(b)].slot,
                             .record_row = b,
                             .columns    = rows[static_cast<std::size_t>(b)].columns});
    }
    const ops::GdpFoldRecords records{
        .input = Tensor(input_plane.data(), DType::BF16, {kChannels, capacity, layers}),
        .key = Tensor(key_plane.data(), DType::BF16, {kKey * kUpdates * kHeads, capacity, layers}),
        .value =
            Tensor(value_plane.data(), DType::BF16, {kValue * kUpdates * kHeads, capacity, layers}),
        .decay = Tensor(decay_plane.data(), DType::FP32, {kHeads, capacity, layers}),
        .beta  = Tensor(beta_plane.data(), DType::FP32, {kUpdates * kHeads, capacity, layers}),
    };
    ops::gated_delta_product_fold(records, width, pool.all_layers_view(), fold_rows, nullptr);
    cuda_synchronize();

    for (int layer = 0; layer < layers; ++layer) {
        const auto l            = static_cast<std::size_t>(layer);
        const std::string label = name + " layer " + std::to_string(layer);
        const std::vector<float> got_states =
            from_device<float>(pool.recurrent[layer].data, slot_elements * slots);
        std::vector<std::uint16_t> window_bits(window_elements * slots);
        CUDA_CHECK(cudaMemcpy(window_bits.data(), pool.conv[layer].data,
                              window_bits.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
        for (int slot = 0; slot < slots; ++slot) {
            const auto slot_begin = static_cast<std::ptrdiff_t>(slot * slot_elements);
            const std::vector<float> got(got_states.begin() + slot_begin,
                                         got_states.begin() + slot_begin +
                                             static_cast<std::ptrdiff_t>(slot_elements));
            const auto row = std::find_if(rows.begin(), rows.end(), [slot](const FoldCaseRow& r) {
                return r.slot == slot && r.columns > 0;
            });
            const std::string slot_label = label + " slot " + std::to_string(slot);
            std::vector<float> expected_window(
                window_start[l].begin() + static_cast<std::ptrdiff_t>(slot * window_elements),
                window_start[l].begin() +
                    static_cast<std::ptrdiff_t>((slot + 1) * window_elements));
            if (row == rows.end()) {
                const std::vector<float> start(recurrent_start[l].begin() + slot_begin,
                                               recurrent_start[l].begin() + slot_begin +
                                                   static_cast<std::ptrdiff_t>(slot_elements));
                failures += verify_exact((slot_label + " untouched").c_str(), got, start);
            } else {
                const int b = static_cast<int>(row - rows.begin());
                // The snapshot form's state after column columns - 1 of row b.
                const auto snapshot_begin = static_cast<std::ptrdiff_t>(
                    (slots + width * b + row->columns - 1) * slot_elements);
                const std::vector<float> snapshot(snapshot_states[l].begin() + snapshot_begin,
                                                  snapshot_states[l].begin() + snapshot_begin +
                                                      static_cast<std::ptrdiff_t>(slot_elements));
                failures +=
                    verify_exact((slot_label + " fold equals snapshot").c_str(), got, snapshot);
                std::vector<double> state(recurrent_start[l].begin() + slot_begin,
                                          recurrent_start[l].begin() + slot_begin +
                                              static_cast<std::ptrdiff_t>(slot_elements));
                std::vector<double> unused(static_cast<std::size_t>(kValue) * kHeads * columns);
                reference(sequences[l], b * width, row->columns, state, unused, [](int) {});
                failures += verify_reduction(slot_label + " fold state",
                                             std::vector<double>(got.begin(), got.end()), state,
                                             state_fp32_criterion());
                // The window after the prefix: the last three of (window || x[0..columns)).
                for (int column = 0; column < row->columns; ++column) {
                    expected_window.erase(expected_window.begin(),
                                          expected_window.begin() + kChannels);
                    const auto x_begin =
                        inputs[l].begin() +
                        static_cast<std::ptrdiff_t>((static_cast<std::size_t>(b) * width + column) *
                                                    kChannels);
                    expected_window.insert(expected_window.end(), x_begin, x_begin + kChannels);
                }
            }
            std::vector<float> got_window(window_elements);
            for (std::size_t i = 0; i < window_elements; ++i) {
                got_window[i] =
                    bf16_to_f32(window_bits[static_cast<std::size_t>(slot) * window_elements + i]);
            }
            failures += verify_exact((slot_label + " window").c_str(), got_window, expected_window);
        }
    }
    failures += pool_memory.verify_guards(name + " pool");
    for (GuardedDeviceBuffer* plane_buffer :
         {&input_plane, &key_plane, &value_plane, &decay_plane, &beta_plane}) {
        failures += plane_buffer->verify_guards(name + " records");
    }
    return failures;
}

int rejection_cases() {
    const Sequence s = make_sequence(2, 4, 77u);
    const DeviceSequence d(s);
    const Views x = views(d, s, 0, 4);
    DeviceBuffer state(static_cast<std::size_t>(kKey) * kValue * 2 * 20 * sizeof(float));
    DeviceBuffer out(static_cast<std::size_t>(kValue) * 2 * 4 * sizeof(std::uint16_t));
    DeviceBuffer slots = to_device_i32(std::vector<int>(13, 0));
    Tensor state_tensor(state.p, DType::FP32, {kKey, kValue, 2});
    Tensor out_tensor(out.p, DType::BF16, {kValue, 2, 4});
    int failures = 0;
    failures += expect_invalid_argument(
        [&] {
            Tensor wide(state.p, DType::FP32, {kKey, kKey, 2});
            ops::gated_delta_product(x.q, x.k, x.v, x.g, x.beta, wide, out_tensor, nullptr);
            return 0;
        },
        "gated_delta_product accepted a 128-wide value state");
    failures += expect_invalid_argument(
        [&] {
            Tensor two_updates(x.k.data, DType::BF16, {kKey, 2, 2, 4});
            ops::gated_delta_product(x.q, two_updates, x.v, x.g, x.beta, state_tensor, out_tensor,
                                     nullptr);
            return 0;
        },
        "gated_delta_product accepted two updates per token");
    failures += expect_invalid_argument(
        [&] {
            Tensor aliased(x.q.data, DType::BF16, {kValue, 2, 4});
            ops::gated_delta_product(x.q, x.k, x.v, x.g, x.beta, state_tensor, aliased, nullptr);
            return 0;
        },
        "gated_delta_product accepted out aliasing q");
    // B = 2 at W = 2 is valid; B > 24 and W > 16 with B > 1 are not.
    auto snapshot = [&](int width, int batch) {
        const Tensor q(x.q.data, DType::BF16, {kKey, 1, width, batch});
        const Tensor k(x.k.data, DType::BF16, {kKey, kUpdates, 1, width * batch});
        const Tensor v(x.v.data, DType::BF16, {kValue, kUpdates, 1, width * batch});
        const Tensor g(x.g.data, DType::FP32, {1, width, batch});
        const Tensor beta(x.beta.data, DType::FP32, {kUpdates, 1, width * batch});
        Tensor states(state.p, DType::FP32, {kKey, kValue, 1, 40});
        Tensor o(out.p, DType::BF16, {kValue, 1, width, batch});
        const Tensor lanes(slots.p, DType::I32, {batch});
        ops::gated_delta_product_snapshot(q, k, v, g, beta, states, lanes, lanes, o, nullptr);
        return 0;
    };
    failures += expect_invalid_argument([&] { return snapshot(1, 25); },
                                        "gated_delta_product_snapshot accepted B = 25");
    failures += expect_invalid_argument([&] { return snapshot(17, 2); },
                                        "gated_delta_product_snapshot accepted W = 17 at B = 2");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cerr << "FAIL: no usable CUDA device\n";
        return 1;
    }
    int failures = 0;
    if (sanitizer_scope(argc, argv)) {
        failures += sequence_case("sanitizer nano prefill", kNanoHeads, {17}, false, 101u);
        failures += snapshot_case("sanitizer nano decode", kNanoHeads, 1, {4, 5, 6, 7},
                                  {0, 1, 2, 3}, 8, 102u);
        failures +=
            snapshot_case("sanitizer nano own slot", kNanoHeads, 4, {0, 4}, {0, 4}, 8, 103u);
        failures += snapshot_case("sanitizer nano decode in place", kNanoHeads, 1, {5, 2, 7, 0},
                                  {5, 2, 7, 0}, 8, 104u, Selectors::Shared);
        failures +=
            batch_fold_case("sanitizer nano round", 2, 4, {{3, 4}, {0, 1}, {5, 0}}, 6, 105u);
    } else {
        failures += rejection_cases();
        failures += sequence_case("nano T=1", kNanoHeads, {1}, false, 1u);
        failures += sequence_case("nano T=2 distinct", kNanoHeads, {2}, true, 2u);
        failures += sequence_case("nano T=37", kNanoHeads, {37}, false, 3u);
        failures += sequence_case("nano T=300 distinct", kNanoHeads, {300}, true, 4u);
        failures += sequence_case("one head T=5", 1, {5}, false, 5u);
        // A partition carries the state between calls exactly as one call does.
        failures += sequence_case("nano partition 13+1+26", kNanoHeads, {13, 1, 26}, true, 6u);
        // Keys and queries near zero exercise the epsilon inside the normalization.
        failures += sequence_case("nano near-zero q/k", kNanoHeads, {17}, false, 7u, 1.0e-4f);
        failures += snapshot_case("nano single lane W=20", kNanoHeads, 20, {3}, {5}, 26, 8u);
        failures +=
            snapshot_case("nano decode B=4", kNanoHeads, 1, {9, 2, 7, 0}, {1, 3, 5, 8}, 10, 9u);
        failures +=
            snapshot_case("nano verify B=16 W=4", kNanoHeads, 4,
                          {64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79},
                          {0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60}, 80, 10u);
        failures +=
            snapshot_case("nano widest B=2 W=16", kNanoHeads, 16, {32, 33}, {0, 16}, 34, 11u);
        // Lane 0 starts from the slot it writes first; lane 1 starts from its last.
        failures += snapshot_case("nano own slots", kNanoHeads, 4, {0, 7}, {0, 4}, 8, 12u);
        // A Program decode round: every lane advances its own slot, one selector tensor for both.
        const std::vector<int> lanes{11, 3, 15, 0, 7, 9, 13, 1, 4, 10, 2, 14, 8, 6, 5, 12};
        failures += snapshot_case("nano decode in place B=16", kNanoHeads, 1, lanes, lanes, 16, 13u,
                                  Selectors::Shared);
        std::vector<int> widest(static_cast<std::size_t>(ops::kGdpSnapshotMaxBatch));
        for (std::size_t row = 0; row < widest.size(); ++row) {
            widest[row] = static_cast<int>((7 * row + 5) % widest.size());
        }
        failures += snapshot_case("nano decode in place B=24", kNanoHeads, 1, widest, widest, 24,
                                  20u, Selectors::Shared);
        // Nano verification rounds: every accepted length, rejected rows and a lane's own slot.
        failures +=
            batch_fold_case("nano round B=4 W=4", 3, 4, {{2, 4}, {0, 1}, {7, 3}, {5, 0}}, 8, 14u);
        failures += batch_fold_case("nano round B=1 W=1", 2, 1, {{1, 1}}, 2, 15u);
        std::vector<FoldCaseRow> wide;
        wide.reserve(ops::kGdpFoldMaxRows);
        for (int lane = 0; lane < ops::kGdpFoldMaxRows; ++lane) {
            wide.push_back({lane, 1 + lane % 4});
        }
        failures += batch_fold_case("nano round B=24 W=4", 2, 4, wide, 24, 19u);
        wide.resize(16);
        failures += batch_fold_case("nano round B=16 W=4", 2, 4, wide, 16, 16u);
        wide.resize(13);
        failures += batch_fold_case("nano round B=13 W=4", 2, 4, wide, 16, 18u);
        failures += batch_fold_case("nano round B=2 W=16", 2, 16, {{0, 16}, {1, 9}}, 2, 17u);
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gated_delta_product\n";
    return failures == 0 ? 0 : 1;
}
