// mhc_coefficients, mhc_read, mhc_write and engram_gate_inject: FP64 oracles of forward.py
// hc_mixes / hc_pre + rmsnorm / hc_post / _engram at the 4 x 5120 residual, including compact
// and wide coefficient calls and both BF16 and I8G32 reads.

#include "core/cuda_event.h"
#include "core/decode_graph.h"
#include "ninfer/ops/engram.h"
#include "ninfer/ops/mhc.h"

#include "ops/op_tester.h"
#include "ops/sanitizer_scope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;

constexpr int kWidth  = 5120;
constexpr int kCopies = 4;
constexpr int kFlat   = kWidth * kCopies;

// FP32 accumulation of 20480-term dot products and the mean of squares, then FP32 sigmoids
// (pre, post) and a softmax with 20 Sinkhorn passes (comb entries lie in [0, 1]). The bounds sit
// below the effect of moving one 1e-6 epsilon or dropping one Sinkhorn pass.
constexpr PointwiseCriterion kMixCriterion{1e-6, 0x1p-18};
constexpr PointwiseCriterion kCombCriterion{7e-7, 0.0};
// Roundoff of a five-term FP32 mix, scaled by the sum of term magnitudes to cover cancellation.
constexpr double kWriteRoundoff = (5.0 * 0x1p-24) / (1.0 - 5.0 * 0x1p-24);
// FP32 mixes and a 5120-term mean of squares, then one BF16 rounding.
constexpr ReductionCriterion kReadCriterion{0x1p-8, 0.0, 0x1p-7};
// I8G32 reads: half a codec step plus the FP32 profile, per element of a group.
constexpr double kReadProfile = 0x1p-14;

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<double> f32_from(const void* device, std::size_t n) {
    const std::vector<float> v = from_device<float>(device, n);
    return {v.begin(), v.end()};
}

std::vector<float> residual(int t, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(t) * kFlat);
    fill_uniform(x, seed, -1.0F, 1.0F);
    for (std::size_t i = 0; i < x.size(); i += 131) { x[i] *= 30.0F; } // residual outliers
    return x;
}

// The read y = rmsnorm(sum_j a_j X_j) * w of column t, in FP64.
std::vector<double> read_ref(const std::vector<double>& x, const std::vector<float>& a,
                             const std::vector<float>& w, int t) {
    std::vector<double> h(kWidth, 0.0);
    double squares = 0.0;
    for (int d = 0; d < kWidth; ++d) {
        for (int j = 0; j < kCopies; ++j) {
            h[d] +=
                static_cast<double>(a[static_cast<std::size_t>(t) * 4 + j]) *
                x[static_cast<std::size_t>(t) * kFlat + static_cast<std::size_t>(j) * kWidth + d];
        }
        squares += h[d] * h[d];
    }
    const double r = 1.0 / std::sqrt(squares / kWidth + 1e-20);
    for (int d = 0; d < kWidth; ++d) { h[d] *= r * w[d]; }
    return h;
}

struct ReadBuffers {
    GuardedDeviceBuffer bf16;
    GuardedDeviceBuffer codes;
    GuardedDeviceBuffer params;
    Tensor bf16_t;
    ops::I8G32Activation i8g32;

    explicit ReadBuffers(int t)
        : bf16(static_cast<std::size_t>(t) * kWidth * 2),
          codes(static_cast<std::size_t>(t) * kWidth),
          params(static_cast<std::size_t>(t) * (kWidth / 32) * 8),
          bf16_t(bf16.data(), DType::BF16, {kWidth, t}),
          i8g32{Tensor(codes.data(), DType::I8, {32, t, kWidth / 32}),
                Tensor(params.data(), DType::FP32, {2, t, kWidth / 32})} {}

    int check(const std::vector<std::vector<double>>& want, int t, const std::string& label) {
        std::vector<double> flat;
        for (const auto& column : want) { flat.insert(flat.end(), column.begin(), column.end()); }
        int failures = verify_reduction(
            label + " BF16 read", from_device_bf16(bf16.data(), flat.size()), flat, kReadCriterion);
        std::vector<std::int8_t> c(static_cast<std::size_t>(t) * kWidth);
        codes.copy_to_host(c.data(), c.size());
        std::vector<float> p(static_cast<std::size_t>(t) * (kWidth / 32) * 2);
        params.copy_to_host(p.data(), p.size() * 4);
        for (int col = 0; col < t && failures == 0; ++col) {
            for (int g = 0; g < kWidth / 32 && failures == 0; ++g) {
                const std::size_t slot = static_cast<std::size_t>(g) * t + col;
                double amax            = 0.0;
                int code_sum           = 0;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(
                        amax,
                        std::fabs(want[static_cast<std::size_t>(
                            col)][32 * static_cast<std::size_t>(g) + static_cast<std::size_t>(i)]));
                    code_sum += c[slot * 32 + static_cast<std::size_t>(i)];
                }
                if (p[2 * slot + 1] != p[2 * slot] * static_cast<float>(code_sum)) {
                    std::cerr << label << ": I8G32 scaled sum mismatch at column " << col
                              << " group " << g << '\n';
                    ++failures;
                }
                for (int i = 0; i < 32; ++i) {
                    const double ref =
                        want[static_cast<std::size_t>(col)]
                            [32 * static_cast<std::size_t>(g) + static_cast<std::size_t>(i)];
                    const double got = c[slot * 32 + i] * static_cast<double>(p[2 * slot]);
                    if (std::fabs(got - ref) >
                        0.5 * p[2 * slot] * (1.0 + 0x1p-10) + kReadProfile * amax) {
                        std::cerr << label << ": I8G32 read column " << col << " row " << 32 * g + i
                                  << " got " << got << " want " << ref << '\n';
                        ++failures;
                        break;
                    }
                }
            }
        }
        return failures + bf16.verify_guards(label) + codes.verify_guards(label) +
               params.verify_guards(label);
    }
};

int run_coefficients(int t, std::uint32_t seed) {
    const std::vector<float> x = residual(t, seed);
    std::vector<float> fn(static_cast<std::size_t>(24) * kFlat), base(24);
    fill_uniform(fn, seed + 1, -0.02F, 0.02F);
    fill_uniform(base, seed + 2, -1.0F, 1.0F);
    const std::vector<float> scale = {0.6F, 1.3F, 2.5F};
    std::vector<double> want;
    for (int c = 0; c < t; ++c) {
        const float* v = x.data() + static_cast<std::size_t>(c) * kFlat;
        double squares = 0.0;
        for (int k = 0; k < kFlat; ++k) { squares += static_cast<double>(v[k]) * v[k]; }
        const double r = 1.0 / std::sqrt(squares / kFlat + 1e-20);
        double m[24];
        for (int o = 0; o < 24; ++o) {
            double dot = 0.0;
            for (int k = 0; k < kFlat; ++k) {
                dot += static_cast<double>(fn[static_cast<std::size_t>(o) * kFlat + k]) * v[k];
            }
            m[o] = dot * r;
        }
        std::vector<double> out(24);
        for (int j = 0; j < 4; ++j) {
            out[j]     = sigmoid(m[j] * scale[0] + base[j]) + 1e-6;
            out[4 + j] = 2.0 * sigmoid(m[4 + j] * scale[1] + base[4 + j]);
        }
        double cm[4][4];
        for (int j = 0; j < 4; ++j) {
            double mx = -1e300;
            for (int k = 0; k < 4; ++k) {
                cm[j][k] = m[8 + 4 * j + k] * scale[2] + base[8 + 4 * j + k];
                mx       = std::max(mx, cm[j][k]);
            }
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) { sum += (cm[j][k] = std::exp(cm[j][k] - mx)); }
            for (int k = 0; k < 4; ++k) { cm[j][k] = cm[j][k] / sum + 1e-6; }
        }
        const auto columns = [&] {
            for (int k = 0; k < 4; ++k) {
                double sum = 1e-6;
                for (int j = 0; j < 4; ++j) { sum += cm[j][k]; }
                for (int j = 0; j < 4; ++j) { cm[j][k] /= sum; }
            }
        };
        columns();
        for (int pass = 1; pass < 20; ++pass) {
            for (int j = 0; j < 4; ++j) {
                double sum = 1e-6;
                for (int k = 0; k < 4; ++k) { sum += cm[j][k]; }
                for (int k = 0; k < 4; ++k) { cm[j][k] /= sum; }
            }
            columns();
        }
        for (int j = 0; j < 4; ++j) {
            for (int k = 0; k < 4; ++k) { out[8 + 4 * j + k] = cm[j][k]; }
        }
        want.insert(want.end(), out.begin(), out.end());
    }
    DeviceBuffer d_x = to_device(x), d_fn = to_device(fn), d_scale = to_device(scale),
                 d_base = to_device(base);
    GuardedDeviceBuffer pre(static_cast<std::size_t>(t) * 16),
        post(static_cast<std::size_t>(t) * 16), comb(static_cast<std::size_t>(t) * 64);
    const auto scratch_bytes = ops::mhc_coefficients_workspace_capacity_bytes(t, t);
    GuardedDeviceBuffer scratch(scratch_bytes);
    const DeviceSpan workspace =
        scratch_bytes == 0 ? DeviceSpan{} : DeviceSpan{scratch.data(), scratch_bytes};
    Tensor pre_t(pre.data(), DType::FP32, {4, t}), post_t(post.data(), DType::FP32, {4, t}),
        comb_t(comb.data(), DType::FP32, {16, t});
    ops::mhc_coefficients(Tensor(d_x.p, DType::FP32, {kWidth, kCopies, t}),
                          Tensor(d_fn.p, DType::FP32, {kFlat, 24}),
                          Tensor(d_scale.p, DType::FP32, {3}), Tensor(d_base.p, DType::FP32, {24}),
                          pre_t, post_t, comb_t, workspace, nullptr);
    cuda_synchronize();
    const std::vector<double> got_pre  = f32_from(pre.data(), static_cast<std::size_t>(t) * 4);
    const std::vector<double> got_post = f32_from(post.data(), static_cast<std::size_t>(t) * 4);
    const std::vector<double> got_comb = f32_from(comb.data(), static_cast<std::size_t>(t) * 16);
    std::vector<double> want_mix, want_comb, got_mix;
    for (int c = 0; c < t; ++c) {
        const auto column = want.begin() + static_cast<std::ptrdiff_t>(c) * 24;
        want_mix.insert(want_mix.end(), column, column + 4);
        got_mix.insert(got_mix.end(), got_pre.begin() + static_cast<std::ptrdiff_t>(c) * 4,
                       got_pre.begin() + static_cast<std::ptrdiff_t>(c) * 4 + 4);
    }
    for (int c = 0; c < t; ++c) {
        const auto column = want.begin() + static_cast<std::ptrdiff_t>(c) * 24;
        want_mix.insert(want_mix.end(), column + 4, column + 8);
        got_mix.insert(got_mix.end(), got_post.begin() + static_cast<std::ptrdiff_t>(c) * 4,
                       got_post.begin() + static_cast<std::ptrdiff_t>(c) * 4 + 4);
        want_comb.insert(want_comb.end(), column + 8, column + 24);
    }
    const std::string label = "mhc_coefficients T=" + std::to_string(t);
    return verify_pointwise(label + " pre/post", got_mix, want_mix, kMixCriterion) +
           verify_pointwise(label + " comb", got_comb, want_comb, kCombCriterion) +
           pre.verify_guards(label) + post.verify_guards(label) + comb.verify_guards(label) +
           scratch.verify_guards(label);
}

enum class Partials { No, Shared, DenseRemote, CompactRemote };

int run_write_read(int t, bool in_place, std::uint32_t seed, Partials kind = Partials::No) {
    const std::vector<float> x = residual(t, seed);
    std::vector<float> f(static_cast<std::size_t>(t) * kWidth),
        post(static_cast<std::size_t>(t) * 4), comb(static_cast<std::size_t>(t) * 16),
        a(static_cast<std::size_t>(t) * 4), w(kWidth);
    fill_uniform(f, seed + 1, -3.0F, 3.0F);
    fill_uniform(post, seed + 2, 0.0F, 2.0F);
    fill_uniform(comb, seed + 3, 0.0F, 0.5F);
    fill_uniform(a, seed + 4, 0.0F, 1.0F);
    fill_uniform(w, seed + 5, 0.5F, 1.5F);
    const bool joined       = kind != Partials::No;
    const bool mapped       = kind == Partials::CompactRemote;
    const int remote_tokens = mapped ? t - 1 : kind == Partials::DenseRemote ? t : 0;
    std::vector<float> shared(f.size());
    std::vector<float> remote(static_cast<std::size_t>(remote_tokens) * kWidth);
    std::vector<std::int32_t> map(static_cast<std::size_t>(t));
    fill_uniform(shared, seed + 6, -1.5F, 1.5F);
    fill_uniform(remote, seed + 7, -3.0F, 3.0F);
    // Observe the raw joined value in copy 0. The required association drops the unit at
    // 2^24 before cancellation; adding remote first would instead leave +1.
    const int witness = mapped ? t - (t % 3 == 1 ? 2 : 1) : 0;
    if (remote_tokens > 0) {
        const int remote_row = mapped ? std::min(t - witness, remote_tokens - 1) : witness;
        f[static_cast<std::size_t>(witness) * kWidth]         = 0x1p24F;
        shared[static_cast<std::size_t>(witness) * kWidth]    = 1.0F;
        remote[static_cast<std::size_t>(remote_row) * kWidth] = -0x1p24F;
        post[static_cast<std::size_t>(witness) * 4]           = 1.0F;
        for (std::size_t j = 0; j < 4; ++j) {
            comb[static_cast<std::size_t>(witness) * 16 + 4 * j] = 0.0F;
        }
    }
    round_to_bf16(remote);
    std::vector<double> total(f.begin(), f.end());
    if (joined) {
        for (int c = 0; c < t; ++c) {
            // Includes omitted, interior and high-clamped columns, in nonidentity order.
            map[static_cast<std::size_t>(c)] = c % 3 == 0 ? -1 : t - c;
            const int r                      = mapped ? std::clamp(t - c, 0, remote_tokens - 1) : c;
            for (int d = 0; d < kWidth; ++d) {
                const auto at     = static_cast<std::size_t>(c) * kWidth + d;
                const float local = static_cast<float>(total[at] + shared[at]);
                total[at]         = local;
                if (remote_tokens > 0 && (!mapped || map[static_cast<std::size_t>(c)] >= 0)) {
                    total[at] =
                        static_cast<float>(static_cast<double>(local) +
                                           remote[static_cast<std::size_t>(r) * kWidth + d]);
                }
            }
        }
    }
    std::vector<double> want_x(x.size()), mix_bound(x.size());
    for (int c = 0; c < t; ++c) {
        for (int k = 0; k < 4; ++k) {
            for (int d = 0; d < kWidth; ++d) {
                double v         = static_cast<double>(post[static_cast<std::size_t>(c) * 4 + k]) *
                                   total[static_cast<std::size_t>(c) * kWidth + d];
                double magnitude = std::fabs(v);
                for (int j = 0; j < 4; ++j) {
                    const double term =
                        static_cast<double>(comb[static_cast<std::size_t>(c) * 16 +
                                                 4 * static_cast<std::size_t>(j) + k]) *
                        x[static_cast<std::size_t>(c) * kFlat +
                          static_cast<std::size_t>(j) * kWidth + d];
                    v += term;
                    magnitude += std::fabs(term);
                }
                const auto i =
                    static_cast<std::size_t>(c) * kFlat + static_cast<std::size_t>(k) * kWidth + d;
                want_x[i]    = v;
                mix_bound[i] = kWriteRoundoff * magnitude;
            }
        }
    }
    std::vector<std::vector<double>> want_y;
    want_y.reserve(static_cast<std::size_t>(t));
    for (int c = 0; c < t; ++c) { want_y.push_back(read_ref(want_x, a, w, c)); }

    DeviceBuffer d_x = to_device(x), d_f = to_device(f), d_post = to_device(post),
                 d_comb = to_device(comb), d_a = to_device(a), d_w = to_device(w);
    GuardedDeviceBuffer out(x.size() * 4);
    ReadBuffers y(t);
    Tensor x_in(d_x.p, DType::FP32, {kWidth, kCopies, t});
    Tensor x_out = in_place ? x_in : Tensor(out.data(), DType::FP32, {kWidth, kCopies, t});
    ops::MhcRead read{Tensor(d_a.p, DType::FP32, {4, t}), Tensor(d_w.p, DType::FP32, {kWidth}),
                      &y.bf16_t, &y.i8g32};
    const DeviceBuffer d_shared = to_device(shared);
    const DeviceBuffer d_remote = remote.empty() ? DeviceBuffer{} : to_device_bf16(remote);
    const DeviceBuffer d_map    = mapped ? to_device(map) : DeviceBuffer{};
    const ops::MhcWritePartials partials{
        .shared = Tensor(d_shared.p, DType::FP32, {kWidth, t}),
        .remote =
            remote.empty() ? Tensor{} : Tensor(d_remote.p, DType::BF16, {kWidth, remote_tokens}),
        .remote_map = mapped ? Tensor(d_map.p, DType::I32, {t}) : Tensor{},
    };
    const auto write = [&](Tensor& in, Tensor& dest, const ops::MhcRead* next, cudaStream_t s) {
        ops::mhc_write(
            Tensor(d_f.p, DType::FP32, {kWidth, t}), in, Tensor(d_post.p, DType::FP32, {4, t}),
            Tensor(d_comb.p, DType::FP32, {16, t}), dest, next, s, joined ? &partials : nullptr);
    };
    if (mapped) {
        CudaStream stream;
        DecodeGraphDefinition definition;
        definition.capture(stream.get(), [&] { write(x_in, x_out, &read, stream.get()); });
        DecodeGraphExecutable executable;
        executable.instantiate(definition);
        executable.launch(stream.get());
        cuda_check(cudaStreamSynchronize(stream.get()), "mhc joined graph");
    } else {
        write(x_in, x_out, &read, nullptr);
        cuda_synchronize();
    }
    const std::string label = "mhc_write T=" + std::to_string(t) +
                              (in_place ? " in place" : " out of place") +
                              (mapped              ? " compact helper graph"
                               : remote_tokens > 0 ? " dense helper"
                               : joined            ? " shared"
                                                   : "");
    const auto check_mix    = [&](std::string_view name, std::span<const double> got) {
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double error = std::fabs(got[i] - want_x[i]);
            if (!(error <= mix_bound[i])) {
                std::cerr << name << ": mix error at " << i << ": " << error << " exceeds "
                          << mix_bound[i] << '\n';
                return 1;
            }
        }
        return 0;
    };
    const auto got_x = f32_from(x_out.data, want_x.size());
    int failures     = check_mix(label, got_x);
    if (remote_tokens > 0) {
        const double joined_probe = got_x[static_cast<std::size_t>(witness) * kFlat];
        if (joined_probe != 0.0 || std::signbit(joined_probe)) {
            std::cerr << label << ": ordered FP32 partial adds must cancel to +0\n";
            ++failures;
        }
    }
    failures += y.check(want_y, t, label);
    if (!in_place) { failures += out.verify_guards(label); }

    // The standalone read of the original residual is independent of the write's partials.
    if (!joined) {
        std::vector<double> x64(x.begin(), x.end());
        std::vector<std::vector<double>> want_read;
        want_read.reserve(static_cast<std::size_t>(t));
        for (int c = 0; c < t; ++c) { want_read.push_back(read_ref(x64, a, w, c)); }
        DeviceBuffer d_x2 = to_device(x);
        ReadBuffers y2(t);
        ops::MhcRead read2{read.weights, read.norm_weight, &y2.bf16_t, &y2.i8g32};
        ops::mhc_read(Tensor(d_x2.p, DType::FP32, {kWidth, kCopies, t}), read2, nullptr);
        cuda_synchronize();
        failures += y2.check(want_read, t, "mhc_read T=" + std::to_string(t));
    }

    // The write alone (no read): the same residual.
    DeviceBuffer d_x3 = to_device(x);
    Tensor x3(d_x3.p, DType::FP32, {kWidth, kCopies, t});
    write(x3, x3, nullptr, nullptr);
    cuda_synchronize();
    failures += check_mix(label + " without read", f32_from(d_x3.p, want_x.size()));
    return failures;
}

int run_engram(int t, std::uint32_t seed) {
    const std::vector<float> x = residual(t, seed);
    std::vector<float> kv(static_cast<std::size_t>(t) * 5 * kWidth), gate(kFlat),
        a(static_cast<std::size_t>(t) * 4), w(kWidth);
    fill_uniform(kv, seed + 1, -2.0F, 2.0F);
    fill_uniform(gate, seed + 2, -1.5F, 1.5F);
    fill_uniform(a, seed + 3, 0.0F, 1.0F);
    fill_uniform(w, seed + 4, 0.5F, 1.5F);
    std::vector<double> want(x.begin(), x.end());
    for (int c = 0; c < t; ++c) {
        const float* key   = kv.data() + static_cast<std::size_t>(c) * 5 * kWidth;
        const float* value = key + kFlat;
        for (int j = 0; j < 4; ++j) {
            double xs = 0.0, ks = 0.0, dot = 0.0;
            for (int d = 0; d < kWidth; ++d) {
                const double xv  = x[static_cast<std::size_t>(c) * kFlat +
                                     static_cast<std::size_t>(j) * kWidth + d];
                const double kv_ = key[j * kWidth + d];
                xs += xv * xv;
                ks += kv_ * kv_;
                dot += xv *
                       gate[static_cast<std::size_t>(j) * kWidth + static_cast<std::size_t>(d)] *
                       kv_;
            }
            const double r = 1.0 / std::sqrt(xs / kWidth + 1e-20) / std::sqrt(ks / kWidth + 1e-20);
            const double s = dot * r / std::sqrt(static_cast<double>(kWidth));
            const double g = sigmoid(std::copysign(std::sqrt(std::max(std::fabs(s), 1e-6)), s));
            for (int d = 0; d < kWidth; ++d) {
                want[static_cast<std::size_t>(c) * kFlat + static_cast<std::size_t>(j) * kWidth +
                     d] += g * value[d];
            }
        }
    }
    std::vector<std::vector<double>> want_y;
    want_y.reserve(static_cast<std::size_t>(t));
    for (int c = 0; c < t; ++c) { want_y.push_back(read_ref(want, a, w, c)); }
    DeviceBuffer d_x = to_device(x), d_kv = to_device(kv), d_gate = to_device(gate),
                 d_a = to_device(a), d_w = to_device(w);
    ReadBuffers y(t);
    Tensor x_t(d_x.p, DType::FP32, {kWidth, kCopies, t});
    ops::MhcRead read{Tensor(d_a.p, DType::FP32, {4, t}), Tensor(d_w.p, DType::FP32, {kWidth}),
                      &y.bf16_t, &y.i8g32};
    ops::engram_gate_inject(Tensor(d_kv.p, DType::FP32, {5 * kWidth, t}),
                            Tensor(d_gate.p, DType::FP32, {kWidth, kCopies}), x_t, &read, nullptr);
    cuda_synchronize();
    const std::string label = "engram_gate_inject T=" + std::to_string(t);
    int failures =
        verify_pointwise(label, f32_from(d_x.p, want.size()), want, PointwiseCriterion{1e-5, 1e-5});
    failures += y.check(want_y, t, label);
    // The injection alone (no read).
    DeviceBuffer d_x2 = to_device(x);
    Tensor x2(d_x2.p, DType::FP32, {kWidth, kCopies, t});
    ops::engram_gate_inject(Tensor(d_kv.p, DType::FP32, {5 * kWidth, t}),
                            Tensor(d_gate.p, DType::FP32, {kWidth, kCopies}), x2, nullptr, nullptr);
    cuda_synchronize();
    return failures + verify_pointwise(label + " without read", f32_from(d_x2.p, want.size()), want,
                                       PointwiseCriterion{1e-5, 1e-5});
}

} // namespace

int main(int argc, char** argv) {
    if (const int status = require_cuda(); status != 0) { return status; }
    int failures = 0;
    try {
        const bool sanitizer = sanitizer_scope(argc, argv);
        // Single column, partial four-column tile, and the first cluster-route width.
        failures += run_coefficients(1, 61U);
        failures += run_coefficients(9, 62U);
        failures += run_coefficients(13, 70U);
        failures += run_write_read(3, true, 63U);
        failures += run_write_read(5, true, 73U, Partials::CompactRemote);
        failures += run_write_read(1, false, 74U, Partials::Shared);
        failures += run_write_read(7, true, 75U, Partials::DenseRemote);
        failures += run_engram(2, 64U);
        if (!sanitizer) {
            failures += run_coefficients(4, 71U);
            failures += run_coefficients(8, 65U);
            failures += run_coefficients(12, 72U);
            failures += run_coefficients(70, 66U);
            failures += run_write_read(1, false, 67U);
            failures += run_write_read(70, true, 68U);
            failures += run_write_read(72, true, 76U, Partials::CompactRemote);
            failures += run_write_read(300, true, 77U, Partials::DenseRemote);
            failures += run_engram(17, 69U);
        }
    } catch (const std::exception& error) {
        std::cerr << "mhc: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " mhc\n";
    return failures == 0 ? 0 : 1;
}
