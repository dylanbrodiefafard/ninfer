#include "ops/linear/s8_a8_test_common.h"

#include "core/arena.h"
#include "core/cuda_event.h"
#include "core/decode_graph.h"
#include "ninfer/ops/grouped_linear.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_pair.h"
#include "ops/op_tester.h"
#include "ops/s8_a8_reference.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace ninfer::test::s8_a8 {
namespace {

// Criterion. The Op forms each 32-K sub-block's integer dot product exactly and accumulates the
// scaled sub-block terms (two per sub-block for GGML_Q5_K) in FP32, then sums at most ten K-split
// partials; the scale products and the stored scaled sums each round once, and the oracle's weight
// is the FP32-rounded normative value while the Op uses the unrounded affine form. The classical
// forward bound of that evaluation is |y - ref| <= (2 K / 32 + 16) u M with u = 2^-24 and
// M = sum_k (|d sc q_k| + |dmin m_k|) |a_k| (|w_k| |a_k| for W8G32_F16S), evaluated in FP64. It is
// pointwise and accounts for cancellation through M, so it needs no separate normwise test. A BF16
// output adds its round-to-nearest error, 2^-8 of the magnitude.
constexpr double kFp32UnitRoundoff = 1.0 / 16777216.0;
constexpr double kBf16UnitRoundoff = 1.0 / 256.0;

struct HostWeight {
    std::vector<std::uint8_t> payload;
    std::uint64_t scale_plane_offset = 0; // W8G32_F16S only
};

HostWeight make_weight(const ProblemCase& p) {
    HostWeight w;
    if (p.qtype == QType::GGML_Q5_K) {
        w.payload = ggml_q5k::random_blocks(p.n, p.k / ggml_q5k::kSuperK, p.seed);
        return w;
    }
    const std::uint64_t code_bytes  = static_cast<std::uint64_t>(p.n) * p.k;
    const std::uint64_t scale_bytes = static_cast<std::uint64_t>(p.n) * (p.k / 32) * 2;
    w.scale_plane_offset            = (code_bytes + 255) / 256 * 256;
    w.payload.assign(w.scale_plane_offset + scale_bytes, 0);
    std::mt19937_64 rng(p.seed);
    for (std::uint64_t i = 0; i < code_bytes; ++i) {
        // Signed codes in [-127, 127]; W8G32_F16S excludes -128.
        w.payload[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(rng() % 255) - 127);
    }
    for (std::uint64_t i = 0; i < scale_bytes / 2; ++i) {
        const std::uint64_t r = rng();
        const auto bits =
            static_cast<std::uint16_t>(((3 + r % 8) << 10) | ((r >> 8) & 0x3FFU)); // [2^-12, 2^-4)
        std::memcpy(w.payload.data() + w.scale_plane_offset + 2 * i, &bits, 2);
    }
    return w;
}

Weight device_weight(const ProblemCase& p, const HostWeight& host, void* device) {
    Weight w;
    w.payload         = device;
    w.payload_bytes   = host.payload.size();
    w.qtype           = p.qtype;
    w.shape[0]        = p.n;
    w.shape[1]        = p.k;
    w.padded_shape[0] = p.n;
    w.padded_shape[1] = p.k;
    w.ndim            = 2;
    w.n               = p.n;
    w.k               = p.k;
    w.qdata           = device;
    if (p.qtype == QType::GGML_Q5_K) {
        w.layout     = QuantLayout::Contiguous;
        w.group_size = ggml_q5k::kSuperK;
        w.group      = ggml_q5k::kSuperK;
    } else {
        w.layout      = QuantLayout::RowSplit;
        w.group_size  = 32;
        w.group       = 32;
        w.scale_dtype = DType::FP16;
        w.scales      = static_cast<std::uint8_t*>(device) + host.scale_plane_offset;
    }
    return w;
}

// One decoded oracle row: the normative weight and the term magnitude of every K.
struct OracleRow {
    std::vector<double> weight;
    std::vector<double> magnitude;
};

OracleRow decode_row(const ProblemCase& p, const HostWeight& host, std::int32_t row) {
    OracleRow out{std::vector<double>(p.k), std::vector<double>(p.k)};
    if (p.qtype == QType::GGML_Q5_K) {
        const std::uint8_t* blocks = host.payload.data() + static_cast<std::size_t>(row) *
                                                               (p.k / ggml_q5k::kSuperK) *
                                                               ggml_q5k::kBlockBytes;
        for (std::int32_t k = 0; k < p.k; ++k) {
            const std::uint8_t* block =
                blocks + static_cast<std::size_t>(k / ggml_q5k::kSuperK) * ggml_q5k::kBlockBytes;
            const ggml_q5k::Terms terms = ggml_q5k::terms(block, k % ggml_q5k::kSuperK);
            out.weight[k]    = static_cast<double>(ggml_q5k::weight(block, k % ggml_q5k::kSuperK));
            out.magnitude[k] = std::fabs(terms.scaled_code) + std::fabs(terms.min);
        }
        return out;
    }
    for (std::int32_t k = 0; k < p.k; ++k) {
        const auto code =
            static_cast<std::int8_t>(host.payload[static_cast<std::size_t>(row) * p.k + k]);
        std::uint16_t scale_bits = 0;
        std::memcpy(&scale_bits,
                    host.payload.data() + host.scale_plane_offset +
                        2 * (static_cast<std::size_t>(row) * (p.k / 32) + k / 32),
                    2);
        out.weight[k]    = static_cast<double>(code) * ggml_q5k::half_value(scale_bits);
        out.magnitude[k] = std::fabs(out.weight[k]);
    }
    return out;
}

std::vector<std::int32_t> sample_rows(const ProblemCase& p) {
    std::set<std::int32_t> rows;
    const std::int32_t group_rows = p.n / p.groups;
    for (std::int32_t r = 0; r < 32; ++r) {
        rows.insert(r);
        rows.insert(p.n - 1 - r);
    }
    for (std::int32_t g = 1; g < p.groups; ++g) {
        for (std::int32_t r = -8; r < 8; ++r) { rows.insert(g * group_rows + r); }
    }
    std::mt19937 rng(p.seed ^ 0x9e3779b9U);
    while (rows.size() < 160) { rows.insert(static_cast<std::int32_t>(rng() % p.n)); }
    return {rows.begin(), rows.end()};
}

std::vector<std::int32_t> sample_columns(std::int32_t t, std::uint32_t seed) {
    std::set<std::int32_t> columns;
    if (t <= 80) {
        for (std::int32_t c = 0; c < t; ++c) { columns.insert(c); }
        return {columns.begin(), columns.end()};
    }
    for (std::int32_t c = 0; c < 16; ++c) {
        columns.insert(c);
        columns.insert(t - 1 - c);
    }
    for (const std::int32_t c : {63, 64, 65}) { columns.insert(c); }
    std::mt19937 rng(seed);
    while (columns.size() < 64) { columns.insert(static_cast<std::int32_t>(rng() % t)); }
    return {columns.begin(), columns.end()};
}

// Activation values: BF16-rounded uniform values whose magnitude varies per column, plus an
// all-zero group in column 0.
i8g32::HostActivation make_activation(std::int32_t rows, std::int32_t t, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(rows) * t);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    for (std::int32_t c = 0; c < t; ++c) {
        const float magnitude = 0.25F + static_cast<float>(c % 7);
        for (std::int32_t r = 0; r < rows; ++r) {
            v[static_cast<std::size_t>(c) * rows + r] = magnitude * unit(rng);
        }
    }
    std::fill(v.begin(), v.begin() + 32, 0.0F);
    round_to_bf16(v);
    return i8g32::quantize(v, rows, t);
}

struct DeviceActivation {
    DeviceBuffer codes;
    DeviceBuffer params;

    [[nodiscard]] ops::I8G32Activation columns(std::int32_t rows, std::int32_t max_t,
                                               std::int32_t first, std::int32_t t) const {
        const ops::I8G32Activation all{Tensor(codes.p, DType::I8, {32, max_t, rows / 32}),
                                       Tensor(params.p, DType::FP32, {2, max_t, rows / 32})};
        return ops::i8g32_activation_columns(all, first, t);
    }
};

void run_op(const ProblemCase& p, const ops::I8G32Activation& x, const Weight& w, Tensor& out,
            cudaStream_t stream) {
    if (p.groups == 1) {
        ops::linear(x, w, out, stream);
    } else {
        ops::grouped_linear(x, w, p.groups, out, stream);
    }
}

std::vector<double> read_output(const GuardedDeviceBuffer& buffer, DType dtype, std::size_t count) {
    std::vector<double> values(count);
    if (dtype == DType::FP32) {
        std::vector<float> raw(count);
        buffer.copy_to_host(raw.data(), count * sizeof(float));
        std::copy(raw.begin(), raw.end(), values.begin());
    } else {
        std::vector<std::uint16_t> raw(count);
        buffer.copy_to_host(raw.data(), count * sizeof(std::uint16_t));
        std::transform(raw.begin(), raw.end(), values.begin(),
                       [](std::uint16_t bits) { return static_cast<double>(bf16_to_f32(bits)); });
    }
    return values;
}

// `got` holds the outputs of activation columns [first, first + t).
int check_case(const ProblemCase& p, const std::vector<OracleRow>& oracle_rows,
               const std::vector<std::int32_t>& rows, const i8g32::HostActivation& x,
               std::int32_t first, std::int32_t t, DType dtype, const std::vector<double>& got) {
    const std::int32_t group_rows = p.n / p.groups;
    const double coefficient      = (2.0 * p.k / 32.0 + 16.0) * kFp32UnitRoundoff;
    double worst_ratio            = 0.0;
    std::int64_t violations       = 0;
    std::int64_t checked          = 0;
    std::vector<double> a(static_cast<std::size_t>(x.k));
    for (const std::int32_t c : sample_columns(t, p.seed + static_cast<std::uint32_t>(t))) {
        for (std::int32_t r = 0; r < x.k; ++r) { a[r] = x.value(r, first + c); }
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const std::int32_t row   = rows[i];
            const std::int32_t slice = (row / group_rows) * p.k;
            double ref               = 0.0;
            double magnitude         = 0.0;
            for (std::int32_t k = 0; k < p.k; ++k) {
                ref += oracle_rows[i].weight[k] * a[slice + k];
                magnitude += oracle_rows[i].magnitude[k] * std::fabs(a[slice + k]);
            }
            double limit = coefficient * magnitude;
            if (dtype == DType::BF16) { limit += kBf16UnitRoundoff * (std::fabs(ref) + limit); }
            const double value = got[static_cast<std::size_t>(c) * p.n + row];
            const double error = std::fabs(value - ref);
            ++checked;
            if (!std::isfinite(value) || error > limit) { ++violations; }
            if (limit > 0.0) { worst_ratio = std::max(worst_ratio, error / limit); }
        }
    }
    const char* name = dtype == DType::FP32 ? "FP32" : "BF16";
    if (violations != 0) {
        std::cerr << "FAIL " << p.label << " columns " << first << "+" << t << ' ' << name << ": "
                  << violations << " of " << checked << " outputs exceed the A8 criterion (worst "
                  << worst_ratio << ")\n";
        return 1;
    }
    if (error_stats_enabled()) {
        std::cout << "PASS " << p.label << " T=" << t << ' ' << name << " checked " << checked
                  << " worst " << worst_ratio << " of the criterion\n";
    }
    return 0;
}

int run_graph_replay(const ProblemCase& p, const ops::I8G32Activation& x, const Weight& w,
                     cudaStream_t stream) {
    const std::size_t bytes = static_cast<std::size_t>(p.n) * sizeof(float);
    GuardedDeviceBuffer eager(bytes);
    GuardedDeviceBuffer replayed(bytes);
    replayed.fill(0x7f);
    Tensor eager_out(eager.data(), DType::FP32, {p.n, 1});
    Tensor replay_out(replayed.data(), DType::FP32, {p.n, 1});
    run_op(p, x, w, eager_out, stream);
    cuda_check(cudaStreamSynchronize(stream), "eager call");

    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    run_op(p, x, w, replay_out, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cuda_check(cudaGraphLaunch(exec, stream), "replay");
    cuda_check(cudaStreamSynchronize(stream), "replay");
    cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
    cuda_check(cudaGraphDestroy(graph), "destroy graph");

    std::vector<std::uint8_t> a(bytes);
    std::vector<std::uint8_t> b(bytes);
    eager.copy_to_host(a.data(), bytes);
    replayed.copy_to_host(b.data(), bytes);
    const std::string label = std::string(p.label) + " graph replay";
    return verify_exact(label.c_str(), b, a) + replayed.verify_guards(label);
}

} // namespace

int run_problem(const ProblemCase& p, std::span<const std::int32_t> fp32_tokens,
                std::span<const std::int32_t> bf16_tokens, bool graph_replay) {
    // Columns are taken from offset 0 and, for the offset-slice cases, from kSliceFirst.
    constexpr std::int32_t kSliceFirst = 8;
    std::int32_t max_t                 = 1;
    for (const std::int32_t t : fp32_tokens) { max_t = std::max(max_t, t); }
    for (const std::int32_t t : bf16_tokens) { max_t = std::max(max_t, t); }
    max_t = std::max(max_t, kSliceFirst + 73);

    const HostWeight host_weight = make_weight(p);
    DeviceBuffer weight_storage(host_weight.payload.size());
    weight_storage.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = device_weight(p, host_weight, weight_storage.p);

    const std::int32_t input_rows      = p.groups * p.k;
    const i8g32::HostActivation x_host = make_activation(input_rows, max_t, p.seed + 1);
    DeviceActivation x{DeviceBuffer(x_host.codes.size()),
                       DeviceBuffer(x_host.params.size() * sizeof(float))};
    x.codes.copy_from_host(x_host.codes.data(), x_host.codes.size());
    x.params.copy_from_host(x_host.params.data(), x_host.params.size() * sizeof(float));

    const std::vector<std::int32_t> rows = sample_rows(p);
    std::vector<OracleRow> oracle_rows;
    oracle_rows.reserve(rows.size());
    for (const std::int32_t row : rows) { oracle_rows.push_back(decode_row(p, host_weight, row)); }

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int failures   = 0;
    const auto run = [&](std::int32_t first, std::int32_t t, DType dtype) {
        const std::size_t count = static_cast<std::size_t>(p.n) * t;
        GuardedDeviceBuffer out(count * dtype_size(dtype));
        out.fill(0x7f);
        Tensor result(out.data(), dtype, {p.n, t});
        run_op(p, x.columns(input_rows, max_t, first, t), weight, result, stream);
        cuda_check(cudaStreamSynchronize(stream), "op");
        failures += check_case(p, oracle_rows, rows, x_host, first, t, dtype,
                               read_output(out, dtype, count));
        failures += out.verify_guards(std::string(p.label) + " output");
    };
    for (const std::int32_t t : fp32_tokens) { run(0, t, DType::FP32); }
    for (const std::int32_t t : bf16_tokens) { run(0, t, DType::BF16); }
    for (const std::int32_t t : {1, 73}) { run(kSliceFirst, t, DType::FP32); }
    if (graph_replay) {
        failures += run_graph_replay(p, x.columns(input_rows, max_t, 0, 1), weight, stream);
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    return failures;
}

int run_quantized_grouped(const ProblemCase& p, std::span<const std::int32_t> tokens) {
    constexpr int kOutputGroupRows = 32;
    constexpr int kFirst           = 1;
    const std::int32_t capacity    = *std::max_element(tokens.begin(), tokens.end()) + 3;
    const std::int32_t input_rows  = p.groups * p.k;
    HostWeight host                = make_weight(p);
    // An entire output group is zero, including its Q5_K affine terms.
    std::fill_n(host.payload.begin(), kOutputGroupRows * (host.payload.size() / p.n), 0);
    DeviceBuffer storage(host.payload.size());
    storage.copy_from_host(host.payload.data(), host.payload.size());
    const Weight weight                = device_weight(p, host, storage.p);
    const i8g32::HostActivation x_host = make_activation(input_rows, capacity, p.seed + 1);
    DeviceActivation input{DeviceBuffer(x_host.codes.size()),
                           DeviceBuffer(x_host.params.size() * sizeof(float))};
    input.codes.copy_from_host(x_host.codes.data(), x_host.codes.size());
    input.params.copy_from_host(x_host.params.data(), x_host.params.size() * sizeof(float));
    const std::size_t codes_count     = static_cast<std::size_t>(p.n) * capacity;
    const std::size_t params_count    = 2 * codes_count / kOutputGroupRows;
    const std::size_t workspace_bytes = ops::grouped_linear_i8g32_workspace_bytes(capacity);
    GuardedDeviceBuffer scratch(workspace_bytes);
    const DeviceSpan workspace{scratch.data(), workspace_bytes};
    const CudaStream stream;
    int failures = 0;
    for (const std::int32_t t : tokens) {
        const auto x = input.columns(input_rows, capacity, kFirst, t);
        GuardedDeviceBuffer latent(static_cast<std::size_t>(p.n) * t * sizeof(float));
        Tensor raw(latent.data(), DType::FP32, {p.n, t});
        ops::grouped_linear(x, weight, p.groups, raw, stream.get());
        std::vector<std::int8_t> codes(codes_count), control_codes(codes_count);
        std::vector<float> params(params_count), control_params(params_count);
        const auto read_activation = [&](bool fused, auto& c, auto& s) {
            GuardedDeviceBuffer code_buffer(codes_count);
            GuardedDeviceBuffer param_buffer(params_count * sizeof(float));
            code_buffer.fill(0x59);
            param_buffer.fill(0x59);
            const std::int32_t out_groups = p.n / kOutputGroupRows;
            const ops::I8G32Activation all{
                Tensor(code_buffer.data(), DType::I8, {kOutputGroupRows, capacity, out_groups}),
                Tensor(param_buffer.data(), DType::FP32, {2, capacity, out_groups})};
            auto out = ops::i8g32_activation_columns(all, kFirst, t);
            if (fused) {
                ops::grouped_linear(x, weight, p.groups, out, workspace, stream.get());
            } else {
                ops::i8g32_quantize(raw, out, stream.get());
            }
            cuda_check(cudaStreamSynchronize(stream.get()), "quantized grouped projection");
            code_buffer.copy_to_host(c.data(), codes_count);
            param_buffer.copy_to_host(s.data(), params_count * sizeof(float));
            failures += code_buffer.verify_guards("grouped_linear I8G32 codes");
            failures += param_buffer.verify_guards("grouped_linear I8G32 params");
        };
        read_activation(true, codes, params);
        read_activation(false, control_codes, control_params);
        // Supplement the mathematical oracle with profile parity and padding/offset checks.
        failures += verify_exact("grouped_linear I8G32 codes", codes, control_codes);
        if (std::memcmp(params.data(), control_params.data(), params_count * sizeof(float)) != 0) {
            std::cerr << "FAIL grouped_linear I8G32 parameter bytes T=" << t << '\n';
            ++failures;
        }

        const std::int32_t group_rows        = p.n / p.groups;
        const std::int32_t groups_per_matrix = group_rows / kOutputGroupRows;
        const double coefficient             = (2.0 * p.k / 32.0 + 16.0) * kFp32UnitRoundoff;
        for (const std::int32_t group :
             {0, groups_per_matrix - 1, groups_per_matrix, p.n / kOutputGroupRows - 1}) {
            const std::int32_t slice = (group / groups_per_matrix) * p.k;
            std::array<OracleRow, kOutputGroupRows> weights;
            for (int i = 0; i < kOutputGroupRows; ++i) {
                weights[i] = decode_row(p, host, group * kOutputGroupRows + i);
            }
            for (std::int32_t c = 0; c < t; ++c) {
                const auto slot         = static_cast<std::size_t>(group) * capacity + kFirst + c;
                const float scale       = params[2 * slot];
                double amax             = 0.0;
                double projection_error = 0.0;
                int code_sum            = 0;
                bool ok                 = std::isfinite(scale) && scale >= 0.0F;
                for (int i = 0; i < kOutputGroupRows; ++i) {
                    double ref       = 0.0;
                    double magnitude = 0.0;
                    for (std::int32_t k = 0; k < p.k; ++k) {
                        const double a = x_host.value(slice + k, kFirst + c);
                        ref += weights[i].weight[k] * a;
                        magnitude += weights[i].magnitude[k] * std::fabs(a);
                    }
                    // NOLINTNEXTLINE(bugprone-signed-char-misuse): I8G32 codes are signed values.
                    const int code     = static_cast<int>(codes[kOutputGroupRows * slot + i]);
                    const double bound = coefficient * magnitude;
                    amax               = std::max(amax, std::fabs(ref));
                    projection_error   = std::max(projection_error, bound);
                    // Half a code step plus FP32 division rounding, on top of the dot bound.
                    ok &= code >= -127 && std::fabs(code * static_cast<double>(scale) - ref) <=
                                              bound + 0.501 * scale;
                    code_sum += code;
                }
                ok &= std::fabs(static_cast<double>(scale) * 127.0 - amax) <=
                      projection_error + (amax + projection_error) * kFp32UnitRoundoff;
                ok &= params[2 * slot + 1] == scale * static_cast<float>(code_sum);
                if (!ok) {
                    std::cerr << "FAIL grouped_linear I8G32 FP64 oracle T=" << t
                              << " group=" << group << " column=" << c << '\n';
                    ++failures;
                }
            }
        }
    }
    return failures + scratch.verify_guards("grouped_linear I8G32 workspace");
}

int run_pair(const ProblemCase& first, const ProblemCase& second,
             std::span<const std::int32_t> tokens) {
    std::int32_t max_t = 1;
    for (const std::int32_t t : tokens) { max_t = std::max(max_t, t); }

    struct Part {
        const ProblemCase& p;
        HostWeight host;
        DeviceBuffer storage;
        Weight weight;
        std::vector<std::int32_t> rows;
        std::vector<OracleRow> oracle;
    };

    const auto make_part = [](const ProblemCase& p) {
        HostWeight host = make_weight(p);
        DeviceBuffer storage(host.payload.size());
        storage.copy_from_host(host.payload.data(), host.payload.size());
        const Weight weight            = device_weight(p, host, storage.p);
        std::vector<std::int32_t> rows = sample_rows(p);
        std::vector<OracleRow> oracle;
        oracle.reserve(rows.size());
        for (const std::int32_t row : rows) { oracle.push_back(decode_row(p, host, row)); }
        return Part{p,      std::move(host), std::move(storage),
                    weight, std::move(rows), std::move(oracle)};
    };
    Part parts[2] = {make_part(first), make_part(second)};

    const i8g32::HostActivation x_host = make_activation(first.k, max_t, first.seed + 1);
    DeviceActivation x{DeviceBuffer(x_host.codes.size()),
                       DeviceBuffer(x_host.params.size() * sizeof(float))};
    x.codes.copy_from_host(x_host.codes.data(), x_host.codes.size());
    x.params.copy_from_host(x_host.params.data(), x_host.params.size() * sizeof(float));

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int failures   = 0;
    const auto run = [&](std::int32_t t, DType dtype) {
        const ops::I8G32Activation columns = x.columns(first.k, max_t, 0, t);
        const auto bytes_of                = [&](const Part& part) {
            return static_cast<std::size_t>(part.p.n) * t * dtype_size(dtype);
        };
        GuardedDeviceBuffer paired[2] = {GuardedDeviceBuffer(bytes_of(parts[0])),
                                         GuardedDeviceBuffer(bytes_of(parts[1]))};
        GuardedDeviceBuffer single[2] = {GuardedDeviceBuffer(bytes_of(parts[0])),
                                         GuardedDeviceBuffer(bytes_of(parts[1]))};
        for (std::size_t i = 0; i < 2; ++i) {
            paired[i].fill(0x7f);
            single[i].fill(0x3c);
        }
        Tensor paired_first(paired[0].data(), dtype, {parts[0].p.n, t});
        Tensor paired_second(paired[1].data(), dtype, {parts[1].p.n, t});
        Tensor single_first(single[0].data(), dtype, {parts[0].p.n, t});
        Tensor single_second(single[1].data(), dtype, {parts[1].p.n, t});
        ops::linear_pair(columns, parts[0].weight, parts[1].weight, paired_first, paired_second,
                         stream);
        ops::linear(columns, parts[0].weight, single_first, stream);
        ops::linear(columns, parts[1].weight, single_second, stream);
        cuda_check(cudaStreamSynchronize(stream), "pair");
        for (std::size_t i = 0; i < 2; ++i) {
            const Part& part        = parts[i];
            const std::size_t count = static_cast<std::size_t>(part.p.n) * t;
            failures += check_case(part.p, part.oracle, part.rows, x_host, 0, t, dtype,
                                   read_output(paired[i], dtype, count));
            const std::size_t bytes = count * dtype_size(dtype);
            std::vector<std::uint8_t> a(bytes);
            std::vector<std::uint8_t> b(bytes);
            paired[i].copy_to_host(a.data(), bytes);
            single[i].copy_to_host(b.data(), bytes);
            const std::string label =
                std::string(part.p.label) + " pair T=" + std::to_string(t) + " vs linear";
            failures += verify_exact(label.c_str(), a, b) + paired[i].verify_guards(label);
        }
    };
    bool bf16_wide = false;
    for (const std::int32_t t : tokens) {
        run(t, DType::FP32);
        if (t == 1 || (t > 16 && !bf16_wide)) {
            run(t, DType::BF16);
            bf16_wide = bf16_wide || t > 16;
        }
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    return failures;
}

int run_clamped_swiglu(const ProblemCase& gate, const ProblemCase& up,
                       std::span<const std::int32_t> tokens) {
    constexpr int kRowsPerGroup = 32;
    constexpr int kFirst        = 1;
    const int capacity          = *std::max_element(tokens.begin(), tokens.end()) + 2;
    HostWeight host_gate        = make_weight(gate);
    const HostWeight host_up    = make_weight(up);
    // Provably zero codec output for one group, regardless of the up projection.
    std::fill_n(host_gate.payload.begin(), kRowsPerGroup * (host_gate.payload.size() / gate.n), 0);
    DeviceBuffer gate_storage(host_gate.payload.size()), up_storage(host_up.payload.size());
    gate_storage.copy_from_host(host_gate.payload.data(), host_gate.payload.size());
    up_storage.copy_from_host(host_up.payload.data(), host_up.payload.size());
    const Weight w_gate = device_weight(gate, host_gate, gate_storage.p);
    const Weight w_up   = device_weight(up, host_up, up_storage.p);
    const auto host_x   = make_activation(gate.k, capacity, gate.seed + 1);
    const DeviceActivation x{to_device(host_x.codes), to_device(host_x.params)};
    const auto workspace_bytes = ops::linear_clamped_swiglu_i8g32_workspace_bytes(capacity);
    const DeviceBuffer scratch(workspace_bytes);
    const DeviceSpan workspace{scratch.p, workspace_bytes};
    const std::size_t count        = static_cast<std::size_t>(capacity) * gate.n;
    const std::size_t params_count = 2 * count / kRowsPerGroup;
    GuardedDeviceBuffer code_out(count), param_out(params_count * sizeof(float));
    const ops::I8G32Activation output{
        Tensor(code_out.data(), DType::I8, {kRowsPerGroup, capacity, gate.n / kRowsPerGroup}),
        Tensor(param_out.data(), DType::FP32, {2, capacity, gate.n / kRowsPerGroup})};
    const CudaStream stream;
    int failures = 0;
    for (const int t : tokens) {
        code_out.fill(0x59);
        param_out.fill(0x59);
        const auto xv      = x.columns(gate.k, capacity, kFirst, t);
        auto y             = ops::i8g32_activation_columns(output, kFirst, t);
        const auto enqueue = [&] {
            ops::linear_clamped_swiglu_i8g32(xv, w_gate, w_up, y, workspace, stream.get());
        };
        if (t == 12) {
            DecodeGraphDefinition definition;
            definition.capture(stream.get(), enqueue);
            DecodeGraphExecutable executable;
            executable.instantiate(definition);
            executable.launch(stream.get());
            cuda_check(cudaStreamSynchronize(stream.get()), "projected SwiGLU graph");
        } else {
            enqueue();
            cuda_check(cudaStreamSynchronize(stream.get()), "projected SwiGLU");
        }
        const auto codes     = from_device<std::int8_t>(code_out.data(), count);
        const auto params    = from_device<float>(param_out.data(), params_count);
        const auto untouched = [](std::span<const std::byte> bytes) {
            return std::ranges::all_of(bytes,
                                       [](std::byte byte) { return byte == std::byte{0x59}; });
        };
        const auto code_bytes  = std::as_bytes(std::span(codes));
        const auto param_bytes = std::as_bytes(std::span(params));
        for (int group = 0; group < gate.n / kRowsPerGroup; ++group) {
            for (int c = 0; c < capacity; ++c) {
                if (c >= kFirst && c < kFirst + t) { continue; }
                const auto slot = static_cast<std::size_t>(group) * capacity + c;
                if (!untouched(code_bytes.subspan(kRowsPerGroup * slot, kRowsPerGroup)) ||
                    !untouched(param_bytes.subspan(2 * sizeof(float) * slot, 2 * sizeof(float)))) {
                    std::cerr << "FAIL projected SwiGLU wrote outside slice T=" << t
                              << " group=" << group << " column=" << c << '\n';
                    ++failures;
                }
            }
        }
        constexpr double kSiluLipschitz = 1.1;
        constexpr double kProfile       = 0x1p-17;
        const double dot_coefficient    = (2.0 * gate.k / 32.0 + 16.0) * kFp32UnitRoundoff;
        const auto dot                  = [&](const OracleRow& row, int column) {
            double value     = 0.0;
            double magnitude = 0.0;
            for (int k = 0; k < gate.k; ++k) {
                const double a = host_x.value(k, column);
                value += row.weight[k] * a;
                magnitude += row.magnitude[k] * std::fabs(a);
            }
            return std::pair{value, dot_coefficient * magnitude};
        };
        bool gate_clamped = false, up_clamped_low = false, up_clamped_high = false;
        for (const int group : {0, 1, 17, gate.n / kRowsPerGroup - 1}) {
            std::array<OracleRow, kRowsPerGroup> g_rows, u_rows;
            for (int i = 0; i < kRowsPerGroup; ++i) {
                g_rows[i] = decode_row(gate, host_gate, group * kRowsPerGroup + i);
                u_rows[i] = decode_row(up, host_up, group * kRowsPerGroup + i);
            }
            for (int column = kFirst; column < kFirst + t; ++column) {
                const auto slot   = static_cast<std::size_t>(group) * capacity + column;
                const float scale = params[2 * slot];
                bool ok           = std::isfinite(scale) && scale >= 0.0F;
                int sum           = 0;
                double maximum    = 0.0;
                double bound      = 0.0;
                for (int i = 0; i < kRowsPerGroup; ++i) {
                    const auto [g, eg] = dot(g_rows[i], column);
                    const auto [u, eu] = dot(u_rows[i], column);
                    gate_clamped |= g - eg > 10.0;
                    up_clamped_low |= u + eu < -10.0;
                    up_clamped_high |= u - eu > 10.0;
                    const double gc   = std::min(g, 10.0);
                    const double uc   = std::clamp(u, -10.0, 10.0);
                    const double silu = gc / (1.0 + std::exp(-gc));
                    const double ref  = silu * uc;
                    // Propagate the K reduction bound through the clamped intervals, then
                    // include sigmoid arithmetic and half of one quantization step.
                    const double dg    = kSiluLipschitz * std::max(std::min(g + eg, 10.0) - gc,
                                                                   gc - std::min(g - eg, 10.0));
                    const double du    = std::max(std::clamp(u + eu, -10.0, 10.0) - uc,
                                                  uc - std::clamp(u - eu, -10.0, 10.0));
                    const double error = dg * std::fabs(uc) + (std::fabs(silu) + dg) * du +
                                         kProfile * std::fabs(ref);
                    maximum            = std::max(maximum, std::fabs(ref));
                    bound              = std::max(bound, error);
                    // NOLINTNEXTLINE(bugprone-signed-char-misuse): I8G32 codes are signed values.
                    const int code = static_cast<int>(codes[kRowsPerGroup * slot + i]);
                    sum += code;
                    ok &= code >= -127 && std::fabs(code * static_cast<double>(scale) - ref) <=
                                              error + 0.501 * scale;
                }
                ok &= std::fabs(127.0 * scale - maximum) <= bound + maximum * kFp32UnitRoundoff;
                ok &= params[2 * slot + 1] == scale * static_cast<float>(sum);
                if (!ok) {
                    std::cerr << "FAIL projected SwiGLU FP64 oracle T=" << t << " group=" << group
                              << " column=" << column << '\n';
                    ++failures;
                }
            }
        }
        if (!gate_clamped || !up_clamped_low || !up_clamped_high) {
            std::cerr << "FAIL projected SwiGLU fixture did not exercise all clamps at T=" << t
                      << '\n';
            ++failures;
        }
        failures += code_out.verify_guards("projected SwiGLU codes");
        failures += param_out.verify_guards("projected SwiGLU params");
    }
    return failures;
}

} // namespace ninfer::test::s8_a8
