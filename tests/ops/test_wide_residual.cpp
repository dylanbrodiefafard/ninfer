// Mistral 5 Nano wide-residual Ops against independent FP64 oracles (ninfer/ops/wide_residual.h).
#include "ninfer/ops/wide_residual.h"
#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHidden  = ops::kWideResidualHidden;
constexpr std::int32_t kStreams = ops::kWideResidualStreams;

// One BF16 rounding of the output is at most 2^-8 relative (half an ulp at the bottom of a
// binade). The read may also round its FP32 mix to the other BF16 neighbour of the FP64 mix (when
// the mix lies within FP32 error of a midpoint): one whole ulp of the mix, up to 2^-7 relative,
// carried through the normalization's linear scale, so the read allows 2^-7 + 2^-8. The write's
// FP32 arithmetic adds about 2^-23 of the operand magnitudes, which the absolute term covers for
// updates that cancel the retained stream.
constexpr PointwiseCriterion read_criterion() {
    return {/*absolute*/ 1.0e-6, /*relative*/ 1.172e-2};
}

constexpr PointwiseCriterion write_criterion() {
    return {/*absolute*/ 1.0e-5, /*relative*/ 3.91e-3};
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double bf16_round(double x) {
    return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(x))));
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

GuardedDeviceBuffer upload(const void* host, std::size_t bytes) {
    GuardedDeviceBuffer buffer(bytes);
    buffer.copy_from_host(host, bytes);
    return buffer;
}

// Streams with per-stream magnitudes 1, 4 and 0.25, the spread the model's streams reach.
std::vector<float> make_streams(std::int32_t tokens, std::uint32_t seed) {
    std::vector<float> streams(static_cast<std::size_t>(kHidden) * kStreams * tokens);
    fill_uniform(streams, seed, -1.0F, 1.0F);
    constexpr std::array<float, kStreams> kScale = {1.0F, 4.0F, 0.25F};
    for (std::size_t i = 0; i < streams.size(); ++i) {
        streams[i] *= kScale[(i / kHidden) % kStreams];
    }
    round_to_bf16(streams);
    return streams;
}

int broadcast_case(std::int32_t tokens) {
    const std::string label = "wide_residual_broadcast T=" + std::to_string(tokens);
    std::vector<float> embedding(static_cast<std::size_t>(kHidden) * tokens);
    fill_uniform(embedding, 7U + static_cast<std::uint32_t>(tokens), -2.0F, 2.0F);
    const auto embedding_bits = encode_bf16(embedding);
    auto device_embedding =
        upload(embedding_bits.data(), embedding_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_streams(embedding_bits.size() * kStreams * sizeof(std::uint16_t));
    Tensor embedding_tensor(device_embedding.data(), DType::BF16, {kHidden, tokens});
    Tensor streams_tensor(device_streams.data(), DType::BF16, {kHidden, kStreams, tokens});
    ops::wide_residual_broadcast(embedding_tensor, streams_tensor, nullptr);
    cuda_synchronize();

    std::vector<std::uint16_t> expected(embedding_bits.size() * kStreams);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t s = 0; s < kStreams; ++s) {
            for (std::int32_t d = 0; d < kHidden; ++d) {
                expected[(static_cast<std::size_t>(t) * kStreams + s) * kHidden + d] =
                    embedding_bits[static_cast<std::size_t>(t) * kHidden + d];
            }
        }
    }
    int failures =
        verify_exact(label.c_str(),
                     from_device<std::uint16_t>(device_streams.data(), expected.size()), expected);
    failures += device_streams.verify_guards(label);
    return failures;
}

int read_case(std::int32_t tokens, const std::array<float, kStreams>& logits, std::uint32_t seed) {
    const std::string label =
        "wide_residual_read T=" + std::to_string(tokens) + " seed " + std::to_string(seed);
    const auto streams = make_streams(tokens, seed);
    std::vector<float> norm(kHidden);
    fill_uniform(norm, seed + 1, 0.2F, 2.0F);
    round_to_bf16(norm);

    std::vector<double> expected(static_cast<std::size_t>(kHidden) * tokens);
    std::vector<double> mix(kHidden);
    for (std::int32_t t = 0; t < tokens; ++t) {
        double squares = 0.0;
        for (std::int32_t d = 0; d < kHidden; ++d) {
            double sum = 0.0;
            for (std::int32_t s = 0; s < kStreams; ++s) {
                sum += sigmoid(logits[static_cast<std::size_t>(s)]) *
                       streams[(static_cast<std::size_t>(t) * kStreams + s) * kHidden + d];
            }
            mix[static_cast<std::size_t>(d)] = bf16_round(sum);
            squares += mix[static_cast<std::size_t>(d)] * mix[static_cast<std::size_t>(d)];
        }
        const double inverse_rms =
            1.0 / std::sqrt(squares / kHidden + static_cast<double>(ops::kWideResidualNormEps));
        for (std::int32_t d = 0; d < kHidden; ++d) {
            expected[static_cast<std::size_t>(t) * kHidden + d] =
                mix[static_cast<std::size_t>(d)] * inverse_rms * norm[static_cast<std::size_t>(d)];
        }
    }

    const auto stream_bits = encode_bf16(streams);
    const auto norm_bits   = encode_bf16(norm);
    auto device_streams    = upload(stream_bits.data(), stream_bits.size() * sizeof(std::uint16_t));
    auto device_logits     = upload(logits.data(), sizeof(logits));
    auto device_norm       = upload(norm_bits.data(), norm_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_x(expected.size() * sizeof(std::uint16_t));
    const Tensor streams_tensor(device_streams.data(), DType::BF16, {kHidden, kStreams, tokens});
    const Tensor logits_tensor(device_logits.data(), DType::FP32, {kStreams});
    const Tensor norm_tensor(device_norm.data(), DType::BF16, {kHidden});
    Tensor x_tensor(device_x.data(), DType::BF16, {kHidden, tokens});
    ops::wide_residual_read(streams_tensor, logits_tensor, norm_tensor, x_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_x.data(), expected.size()),
                                    expected, read_criterion());
    failures += device_x.verify_guards(label + " x");
    failures += verify_exact((label + " streams unchanged").c_str(),
                             from_device<std::uint16_t>(device_streams.data(), stream_bits.size()),
                             stream_bits);
    return failures;
}

enum class Placement : std::uint8_t { InPlace, Distinct };
enum class Updates : std::uint8_t { One, Two };

int write_case(std::int32_t tokens, Placement placement, Updates updates,
               const std::array<float, kStreams>& write_logits,
               const std::array<float, kStreams>& retention_logits, std::uint32_t seed) {
    const std::string label = "wide_residual_write T=" + std::to_string(tokens) +
                              (placement == Placement::InPlace ? " in place" : " distinct") +
                              (updates == Updates::Two ? " two updates" : " one update");
    const auto streams      = make_streams(tokens, seed);
    std::vector<float> update(static_cast<std::size_t>(kHidden) * tokens);
    std::vector<float> second(update.size(), 0.0F);
    fill_uniform(update, seed + 1, -3.0F, 3.0F);
    round_to_bf16(update);
    if (updates == Updates::Two) {
        fill_uniform(second, seed + 2, -3.0F, 3.0F);
        round_to_bf16(second);
    }

    std::vector<double> expected(streams.size());
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (std::int32_t s = 0; s < kStreams; ++s) {
            const double write  = 2.0 * sigmoid(write_logits[static_cast<std::size_t>(s)]);
            const double retain = 1.0 - static_cast<double>(ops::kWideResidualMaxForget) *
                                            sigmoid(-retention_logits[static_cast<std::size_t>(s)]);
            for (std::int32_t d = 0; d < kHidden; ++d) {
                const std::size_t column = static_cast<std::size_t>(t) * kHidden + d;
                const std::size_t index =
                    (static_cast<std::size_t>(t) * kStreams + s) * kHidden + d;
                const double u  = static_cast<double>(update[column]) + second[column];
                expected[index] = retain * streams[index] + write * u;
            }
        }
    }

    const auto stream_bits         = encode_bf16(streams);
    const auto update_bits         = encode_bf16(update);
    const auto second_bits         = encode_bf16(second);
    const std::size_t stream_bytes = stream_bits.size() * sizeof(std::uint16_t);
    const std::size_t update_bytes = update_bits.size() * sizeof(std::uint16_t);
    auto device_streams            = upload(stream_bits.data(), stream_bytes);
    GuardedDeviceBuffer device_out(placement == Placement::Distinct ? stream_bytes : 16);
    auto device_update = upload(update_bits.data(), update_bytes);
    auto device_second = upload(second_bits.data(), update_bytes);
    auto device_write  = upload(write_logits.data(), sizeof(write_logits));
    auto device_retain = upload(retention_logits.data(), sizeof(retention_logits));
    void* out = placement == Placement::Distinct ? device_out.data() : device_streams.data();

    const Tensor streams_tensor(device_streams.data(), DType::BF16, {kHidden, kStreams, tokens});
    const Tensor update_tensor(device_update.data(), DType::BF16, {kHidden, tokens});
    const Tensor second_tensor = updates == Updates::Two
                                     ? Tensor(device_second.data(), DType::BF16, {kHidden, tokens})
                                     : Tensor{};
    const Tensor write_tensor(device_write.data(), DType::FP32, {kStreams});
    const Tensor retain_tensor(device_retain.data(), DType::FP32, {kStreams});
    Tensor out_tensor(out, DType::BF16, {kHidden, kStreams, tokens});
    ops::wide_residual_write(streams_tensor, update_tensor, second_tensor, write_tensor,
                             retain_tensor, out_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(out, expected.size()), expected,
                                    write_criterion());
    failures += device_streams.verify_guards(label + " streams");
    failures += device_out.verify_guards(label + " out");
    if (placement == Placement::Distinct) {
        failures += verify_exact(
            (label + " streams unchanged").c_str(),
            from_device<std::uint16_t>(device_streams.data(), stream_bits.size()), stream_bits);
    }
    return failures;
}

// wide_residual_write_read against the separate Ops, whose bits it promises: in place with
// `readers` readers, one or two updates.
int write_read_case(std::int32_t tokens, std::size_t readers, Updates updates, std::uint32_t seed) {
    const std::string label = "wide_residual_write_read T=" + std::to_string(tokens) +
                              " readers=" + std::to_string(readers) +
                              (updates == Updates::Two ? " two updates" : " one update");
    const std::size_t words = static_cast<std::size_t>(kHidden) * tokens;
    const auto random       = [&](std::size_t count, std::uint32_t salt, float low, float high) {
        std::vector<float> values(count);
        fill_uniform(values, seed + salt, low, high);
        return encode_bf16(values);
    };
    const auto stream_bits  = encode_bf16(make_streams(tokens, seed));
    const auto update_bits  = random(words, 1, -3.0F, 3.0F);
    const auto second_bits  = random(words, 2, -3.0F, 3.0F);
    const std::size_t bytes = words * sizeof(std::uint16_t);
    auto separate           = upload(stream_bits.data(), bytes * kStreams);
    auto joint              = upload(stream_bits.data(), bytes * kStreams);
    auto device_update      = upload(update_bits.data(), bytes);
    auto device_second      = upload(second_bits.data(), bytes);
    constexpr std::array kGates{-0.4F, 1.6F,  0.05F, 2.5F,  -3.0F, 0.0F,
                                0.7F,  -1.3F, 2.1F,  -0.2F, 0.4F,  -2.0F};
    auto device_gates = upload(kGates.data(), sizeof(kGates));
    const auto gates  = [&](std::size_t row) {
        return Tensor(static_cast<float*>(device_gates.data()) + row * kStreams, DType::FP32,
                      {kStreams});
    };
    const Tensor update(device_update.data(), DType::BF16, {kHidden, tokens});
    const Tensor second = updates == Updates::Two
                              ? Tensor(device_second.data(), DType::BF16, {kHidden, tokens})
                              : Tensor{};
    Tensor separate_streams(separate.data(), DType::BF16, {kHidden, kStreams, tokens});
    Tensor joint_streams(joint.data(), DType::BF16, {kHidden, kStreams, tokens});

    std::vector<GuardedDeviceBuffer> norms;
    std::vector<GuardedDeviceBuffer> separate_x;
    std::vector<GuardedDeviceBuffer> joint_x;
    std::vector<ops::WideResidualReader> views;
    ops::wide_residual_write(separate_streams, update, second, gates(0), gates(1), separate_streams,
                             nullptr);
    for (std::size_t r = 0; r < readers; ++r) {
        const auto norm_bits = random(kHidden, 3 + static_cast<std::uint32_t>(r), 0.2F, 2.0F);
        norms.push_back(upload(norm_bits.data(), norm_bits.size() * sizeof(std::uint16_t)));
        separate_x.emplace_back(bytes);
        joint_x.emplace_back(bytes);
        views.push_back({.logits = gates(2 + r),
                         .norm   = Tensor(norms.back().data(), DType::BF16, {kHidden}),
                         .x      = Tensor(joint_x.back().data(), DType::BF16, {kHidden, tokens})});
        Tensor x(separate_x.back().data(), DType::BF16, {kHidden, tokens});
        ops::wide_residual_read(separate_streams, views.back().logits, views.back().norm, x,
                                nullptr);
    }
    ops::wide_residual_write_read(joint_streams, update, second, gates(0), gates(1), joint_streams,
                                  views, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " streams").c_str(),
                                from_device<std::uint16_t>(joint.data(), words * kStreams),
                                from_device<std::uint16_t>(separate.data(), words * kStreams));
    failures += joint.verify_guards(label + " streams");
    for (std::size_t r = 0; r < readers; ++r) {
        const std::string name = label + " reader " + std::to_string(r);
        failures += verify_exact(name.c_str(), from_device<std::uint16_t>(joint_x[r].data(), words),
                                 from_device<std::uint16_t>(separate_x[r].data(), words));
        failures += joint_x[r].verify_guards(name);
    }
    return failures;
}

int invalid_argument_cases() {
    constexpr std::int32_t kTokens = 2;
    GuardedDeviceBuffer streams(static_cast<std::size_t>(kHidden) * kStreams * kTokens * 2);
    GuardedDeviceBuffer x(static_cast<std::size_t>(kHidden) * kTokens * 2);
    GuardedDeviceBuffer norm(static_cast<std::size_t>(kHidden) * 2);
    GuardedDeviceBuffer logits(64);
    const Tensor streams_tensor(streams.data(), DType::BF16, {kHidden, kStreams, kTokens});
    const Tensor logits_tensor(logits.data(), DType::FP32, {kStreams});
    const Tensor norm_tensor(norm.data(), DType::BF16, {kHidden});
    int failures = 0;
    failures += expect_invalid_argument(
        [&] {
            Tensor wrong(x.data(), DType::BF16, {2048, kTokens});
            ops::wide_residual_read(streams_tensor, logits_tensor, norm_tensor, wrong, nullptr);
        },
        "wide_residual_read accepted a 2048-wide output");
    failures += expect_invalid_argument(
        [&] {
            Tensor misaligned(static_cast<std::byte*>(x.data()) + 2, DType::BF16,
                              {kHidden, kTokens});
            ops::wide_residual_read(streams_tensor, logits_tensor, norm_tensor, misaligned,
                                    nullptr);
        },
        "wide_residual_read accepted a misaligned output");
    failures += expect_invalid_argument(
        [&] {
            const Tensor half_logits(logits.data(), DType::BF16, {kStreams});
            Tensor out(x.data(), DType::BF16, {kHidden, kTokens});
            ops::wide_residual_read(streams_tensor, half_logits, norm_tensor, out, nullptr);
        },
        "wide_residual_read accepted BF16 logits");
    failures += expect_invalid_argument(
        [&] {
            Tensor shifted(static_cast<std::byte*>(streams.data()) + 16, DType::BF16,
                           {kHidden, kStreams, kTokens});
            const Tensor update(x.data(), DType::BF16, {kHidden, kTokens});
            ops::wide_residual_write(streams_tensor, update, Tensor{}, logits_tensor, logits_tensor,
                                     shifted, nullptr);
        },
        "wide_residual_write accepted partially overlapping streams");
    failures += expect_invalid_argument(
        [&] {
            const Tensor update(streams.data(), DType::BF16, {kHidden, kTokens});
            Tensor out(streams.data(), DType::BF16, {kHidden, kStreams, kTokens});
            ops::wide_residual_write(streams_tensor, update, Tensor{}, logits_tensor, logits_tensor,
                                     out, nullptr);
        },
        "wide_residual_write accepted an update inside its output");
    GuardedDeviceBuffer update(static_cast<std::size_t>(kHidden) * kTokens * 2);
    const auto write_read = [&](std::vector<void*> outputs) {
        std::vector<ops::WideResidualReader> readers;
        for (void* output : outputs) {
            readers.push_back({.logits = logits_tensor,
                               .norm   = norm_tensor,
                               .x      = Tensor(output, DType::BF16, {kHidden, kTokens})});
        }
        Tensor out(streams.data(), DType::BF16, {kHidden, kStreams, kTokens});
        ops::wide_residual_write_read(
            streams_tensor, Tensor(update.data(), DType::BF16, {kHidden, kTokens}), Tensor{},
            logits_tensor, logits_tensor, out, readers, nullptr);
    };
    failures += expect_invalid_argument([&] { write_read({}); },
                                        "wide_residual_write_read accepted no reader");
    failures += expect_invalid_argument([&] { write_read({x.data(), x.data()}); },
                                        "wide_residual_write_read accepted two readers with one x");
    failures += expect_invalid_argument([&] { write_read({update.data()}); },
                                        "wide_residual_write_read accepted x inside its update");
    failures += expect_invalid_argument([&] { write_read({streams.data()}); },
                                        "wide_residual_write_read accepted x inside the streams");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (require_cuda() != 0) { return 1; }
    try {
        int failures                                  = 0;
        constexpr std::array<float, kStreams> kRead   = {0.7F, -1.3F, 2.1F};
        constexpr std::array<float, kStreams> kWrite  = {-0.4F, 1.6F, 0.05F};
        constexpr std::array<float, kStreams> kRetain = {2.5F, -3.0F, 0.0F};
        if (sanitizer_scope(argc, argv)) {
            failures += broadcast_case(3);
            failures += read_case(3, kRead, 11U);
            failures += write_case(3, Placement::InPlace, Updates::Two, kWrite, kRetain, 13U);
            failures += write_case(3, Placement::Distinct, Updates::One, kWrite, kRetain, 17U);
            failures += write_read_case(3, 1, Updates::One, 37U);
            failures += write_read_case(3, 2, Updates::Two, 41U);
        } else {
            for (const std::int32_t tokens : {1, 7, 300}) {
                failures += broadcast_case(tokens);
                failures += read_case(tokens, kRead, 19U + static_cast<std::uint32_t>(tokens));
                for (const Placement placement : {Placement::InPlace, Placement::Distinct}) {
                    for (const Updates updates : {Updates::One, Updates::Two}) {
                        failures += write_case(tokens, placement, updates, kWrite, kRetain,
                                               23U + static_cast<std::uint32_t>(tokens));
                    }
                }
            }
            for (const std::int32_t tokens : {1, 4, 48, 1024}) {
                for (const std::size_t readers : {1U, 2U}) {
                    for (const Updates updates : {Updates::One, Updates::Two}) {
                        failures += write_read_case(tokens, readers, updates,
                                                    43U + static_cast<std::uint32_t>(tokens));
                    }
                }
            }
            // Saturated gates: one stream read alone, and writes at the retention and write
            // extremes.
            failures += read_case(5, {-30.0F, 30.0F, -30.0F}, 29U);
            failures += write_case(5, Placement::InPlace, Updates::Two, {-30.0F, 30.0F, 0.0F},
                                   {30.0F, -30.0F, 0.0F}, 31U);
            failures += invalid_argument_cases();
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " wide_residual\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "wide_residual: " << error.what() << '\n';
        return 1;
    }
}
