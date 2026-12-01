// Benchmark of the DeepSeek-V4.1-Flash dense integer-code Ops through their public contracts:
// `linear` and `grouped_linear` over an I8G32 activation (GGML_Q5_K and W8G32_F16S weights) and
// the GGML_Q5_K `embedding` row gather.
//
// Examples:
//   ./build/bench/ninfer_s8_a8_bench --suite deepseek_v4_1_flash
//   ./build/bench/ninfer_s8_a8_bench --qtype q5k --n 5120 --k 2304 --t 1 --graph-chain 32
//   ./build/bench/ninfer_s8_a8_bench --qtype q5k --n 8192 --k 4096 --groups 8 --t 6
//   ./build/bench/ninfer_s8_a8_bench --embedding --t 1 --table host
//
// Projection timing. The default is one call per sample after an L2 flush (cold weights, event
// timed, so the sample includes the stream launch). --graph-chain N instead captures N calls over
// N distinct weight copies (together larger than the L2 when N is large enough) in one CUDA graph
// and reports the graph time divided by N: the per-call cost without stream-launch overhead,
// which separates kernel time from launch cost. Rates count weight, activation and output bytes.

#include "ninfer/ops/embedding.h"
#include "ninfer/ops/grouped_linear.h"
#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/linear.h"

#include "core/device.h"
#include "ninfer_bench_common.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr double kDramGBs          = 1792.0;
constexpr double kSustainedReadGBs = 1674.5;
constexpr std::size_t kFlushBytes  = 256ULL << 20;
constexpr int kWarmup              = 3;
constexpr int kRepeat              = 30;
constexpr std::int32_t kQ5kVocab   = 129280;
constexpr std::int32_t kQ5kWidth   = 5120;
constexpr std::uint64_t kQ5kBlock  = 176;
constexpr std::uint64_t kQ5kSuperK = 256;

struct Problem {
    const char* label;
    QType qtype;
    std::int32_t n;
    std::int32_t k;
    std::int32_t groups;
};

constexpr Problem kSuite[] = {
    {"attn_q_a", QType::W8G32_F16S, 1280, 5120, 1},
    {"attn_kv", QType::W8G32_F16S, 512, 5120, 1},
    {"attn_q_b", QType::GGML_Q5_K, 32768, 1280, 1},
    {"attn_output_a", QType::GGML_Q5_K, 8192, 4096, 8},
    {"attn_output_b", QType::GGML_Q5_K, 5120, 8192, 1},
    {"shexp_gate_up", QType::GGML_Q5_K, 2304, 5120, 1},
    {"shexp_down", QType::GGML_Q5_K, 5120, 2304, 1},
    {"engram_kv", QType::GGML_Q5_K, 25600, 6144, 1},
    {"output", QType::GGML_Q5_K, 129280, 5120, 1},
};

enum class OutputQuantization : std::uint8_t { None, Separate, Epilogue };

struct Options {
    bool suite      = false;
    bool embedding  = false;
    bool host_table = true;
    Problem problem{"explicit", QType::GGML_Q5_K, 0, 0, 1};
    std::vector<std::int32_t> tokens{1, 6, 16, 72, 4096};
    DType out                       = DType::BF16;
    OutputQuantization quantization = OutputQuantization::None;
    int graph_chain                 = 0;
};

// Pseudo-random weight bytes. GGML_Q5_K d/dmin words are kept finite (bit 14 cleared) so the
// arithmetic stays on ordinary values; timing does not depend on the code values.
__global__ void fill_weight_kernel(std::uint8_t* bytes, std::uint64_t count, bool q5k) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
         i < count; i += stride) {
        std::uint64_t h = (i + 1) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        auto value = static_cast<std::uint8_t>(h >> 24);
        if (q5k && (i % kQ5kBlock) < 4 && (i % 2) == 1) { value &= 0x3F; }
        bytes[i] = value;
    }
}

__global__ void fill_activation_kernel(__nv_bfloat16* values, std::uint64_t count) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = blockIdx.x * static_cast<std::uint64_t>(blockDim.x) + threadIdx.x;
         i < count; i += stride) {
        values[i] = __float2bfloat16(0.5F - static_cast<float>(i % 251ULL) / 250.0F);
    }
}

void fill_weight(DeviceBuffer& buffer, bool q5k, cudaStream_t stream) {
    fill_weight_kernel<<<1024, 256, 0, stream>>>(static_cast<std::uint8_t*>(buffer.p), buffer.bytes,
                                                 q5k);
    CUDA_CHECK(cudaGetLastError());
}

std::uint64_t code_plane_bytes(const Problem& p) { return static_cast<std::uint64_t>(p.n) * p.k; }

std::uint64_t weight_bytes(const Problem& p) {
    if (p.qtype == QType::GGML_Q5_K) {
        return static_cast<std::uint64_t>(p.n) * (p.k / kQ5kSuperK) * kQ5kBlock;
    }
    return (code_plane_bytes(p) + 255) / 256 * 256 +
           static_cast<std::uint64_t>(p.n) * (p.k / 32) * 2;
}

Weight weight_view(const Problem& p, void* device) {
    Weight w;
    w.payload         = device;
    w.payload_bytes   = weight_bytes(p);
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
        w.group_size = static_cast<std::uint32_t>(kQ5kSuperK);
        w.group      = static_cast<std::int32_t>(kQ5kSuperK);
    } else {
        w.layout      = QuantLayout::RowSplit;
        w.group_size  = 32;
        w.group       = 32;
        w.scale_dtype = DType::FP16;
        w.scales = static_cast<std::uint8_t*>(device) + (code_plane_bytes(p) + 255) / 256 * 256;
    }
    return w;
}

void run_projection(const Problem& p, const Options& opt, DeviceBuffer& flush,
                    cudaStream_t stream) {
    const std::int32_t rows  = p.groups * p.k;
    const std::int32_t max_t = *std::max_element(opt.tokens.begin(), opt.tokens.end());
    const int copies         = std::max(1, opt.graph_chain);
    std::vector<DeviceBuffer> weights;
    weights.reserve(static_cast<std::size_t>(copies));
    for (int c = 0; c < copies; ++c) {
        weights.emplace_back(weight_bytes(p));
        fill_weight(weights.back(), p.qtype == QType::GGML_Q5_K, stream);
    }
    DeviceBuffer x(static_cast<std::size_t>(rows) * max_t * 2);
    fill_activation_kernel<<<1024, 256, 0, stream>>>(static_cast<__nv_bfloat16*>(x.p),
                                                     static_cast<std::uint64_t>(rows) * max_t);
    CUDA_CHECK(cudaGetLastError());
    DeviceBuffer codes(static_cast<std::size_t>(rows) * max_t);
    DeviceBuffer params(static_cast<std::size_t>(rows / 32) * max_t * 2 * sizeof(float));
    const ops::I8G32Activation all{Tensor(codes.p, DType::I8, {32, max_t, rows / 32}),
                                   Tensor(params.p, DType::FP32, {2, max_t, rows / 32})};
    {
        ops::I8G32Activation quantized = all;
        ops::i8g32_quantize(Tensor(x.p, DType::BF16, {rows, max_t}), quantized, stream);
    }
    const bool quantized  = opt.quantization != OutputQuantization::None;
    const DType out_dtype = quantized ? DType::FP32 : opt.out;
    const auto out_elems  = static_cast<std::size_t>(p.n) * max_t;
    const auto out_bytes  = out_elems * dtype_size(out_dtype);
    DeviceBuffer out(out_bytes);
    DeviceBuffer out_codes;
    DeviceBuffer out_params;
    ops::I8G32Activation out_storage;
    if (quantized) {
        out_codes   = DeviceBuffer(out_elems);
        out_params  = DeviceBuffer((out_elems / 32) * 2 * sizeof(float));
        out_storage = {Tensor(out_codes.p, DType::I8, {32, max_t, p.n / 32}),
                       Tensor(out_params.p, DType::FP32, {2, max_t, p.n / 32})};
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (const std::int32_t t : opt.tokens) {
        const ops::I8G32Activation xt = ops::i8g32_activation_columns(all, 0, t);
        Tensor result(out.p, out_dtype, {p.n, t});
        auto packed =
            quantized ? ops::i8g32_activation_columns(out_storage, 0, t) : ops::I8G32Activation{};
        const auto call = [&](int copy, cudaStream_t s) {
            const Weight w = weight_view(p, weights[static_cast<std::size_t>(copy)].p);
            if (opt.quantization == OutputQuantization::Epilogue) {
                ops::grouped_linear(xt, w, p.groups, packed, {out.p, out_bytes}, s);
                return;
            }
            if (p.groups == 1) {
                ops::linear(xt, w, result, s);
            } else {
                ops::grouped_linear(xt, w, p.groups, result, s);
            }
            if (quantized) { ops::i8g32_quantize(result, packed, s); }
        };
        ColdTiming timing;
        if (opt.graph_chain > 0) {
            TimedGraph graph;
            graph.capture(stream, [&](cudaStream_t s) {
                for (int c = 0; c < copies; ++c) { call(c, s); }
            });
            timing = measure_graph(graph, stream, kWarmup, kRepeat);
            timing.median_us /= copies;
            timing.min_us /= copies;
            timing.p95_us /= copies;
        } else {
            timing = measure_cold_launch([&](cudaStream_t s) { call(0, s); }, flush, stream,
                                         kWarmup, kRepeat);
        }
        const double bytes =
            static_cast<double>(weight_bytes(p)) +
            static_cast<double>(rows) * t * (1.0 + 8.0 / 32.0) +
            static_cast<double>(p.n) * t *
                (quantized ? 1.0 + 8.0 / 32.0 : static_cast<double>(dtype_size(out_dtype)));
        const double gbs = bytes / (timing.median_us * 1e3);
        std::printf("%-14s %-5s N=%6d K=%5d G=%d T=%5d %s  %9.2f us (min %8.2f p95 %8.2f)  "
                    "%7.1f GB/s  %5.1f%% of %.0f  %5.1f%% of %.1f\n",
                    p.label, p.qtype == QType::GGML_Q5_K ? "Q5_K" : "W8", p.n, p.k, p.groups, t,
                    opt.graph_chain > 0 ? "graph" : "cold ", timing.median_us, timing.min_us,
                    timing.p95_us, gbs, 100.0 * gbs / kDramGBs, kDramGBs,
                    100.0 * gbs / kSustainedReadGBs, kSustainedReadGBs);
    }
}

void run_embedding(const Options& opt, DeviceBuffer& flush, cudaStream_t stream) {
    const std::uint64_t row_bytes   = kQ5kWidth / kQ5kSuperK * kQ5kBlock;
    const std::uint64_t table_bytes = row_bytes * kQ5kVocab;
    DeviceBuffer device_table;
    std::unique_ptr<void, cudaError_t (*)(void*)> host_table(nullptr, cudaFreeHost);
    void* plane = nullptr;
    if (opt.host_table) {
        void* allocation = nullptr;
        CUDA_CHECK(cudaHostAlloc(&allocation, table_bytes, cudaHostAllocMapped));
        host_table.reset(allocation);
        std::memset(allocation, 0x11, table_bytes);
        CUDA_CHECK(cudaHostGetDevicePointer(&plane, allocation, 0));
    } else {
        device_table = DeviceBuffer(table_bytes);
        device_table.fill(0x11);
        plane = device_table.p;
    }
    Weight w;
    w.payload                = plane;
    w.payload_bytes          = table_bytes;
    w.qtype                  = QType::GGML_Q5_K;
    w.shape[0]               = kQ5kVocab;
    w.shape[1]               = kQ5kWidth;
    w.padded_shape[0]        = kQ5kVocab;
    w.padded_shape[1]        = kQ5kWidth;
    w.ndim                   = 2;
    w.qdata                  = plane;
    w.n                      = kQ5kVocab;
    w.k                      = kQ5kWidth;
    w.layout                 = QuantLayout::Contiguous;
    const std::int32_t max_t = *std::max_element(opt.tokens.begin(), opt.tokens.end());
    std::vector<std::int32_t> ids(static_cast<std::size_t>(max_t));
    for (std::int32_t i = 0; i < max_t; ++i) {
        ids[static_cast<std::size_t>(i)] =
            static_cast<std::int32_t>((static_cast<std::int64_t>(i) * 7919 + 13) % kQ5kVocab);
    }
    DeviceBuffer device_ids(ids.size() * sizeof(std::int32_t));
    device_ids.copy_from_host(ids.data(), device_ids.bytes);
    DeviceBuffer out(static_cast<std::size_t>(kQ5kWidth) * max_t * sizeof(float));
    for (const std::int32_t t : opt.tokens) {
        const Tensor input(device_ids.p, DType::I32, {t});
        Tensor result(out.p, DType::FP32, {kQ5kWidth, t});
        const ColdTiming timing =
            measure_cold_launch([&](cudaStream_t s) { ops::embedding(input, w, result, s); }, flush,
                                stream, kWarmup, kRepeat);
        const double bytes = static_cast<double>(row_bytes) * t;
        std::printf(
            "embedding Q5_K %s T=%5d  %9.2f us (min %8.2f p95 %8.2f)  %7.2f GB/s rows read\n",
            opt.host_table ? "mapped-host" : "device", t, timing.median_us, timing.min_us,
            timing.p95_us, bytes / (timing.median_us * 1e3));
    }
}

std::vector<std::int32_t> parse_list(std::string_view text) {
    std::vector<std::int32_t> values;
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        values.push_back(parse_number<std::int32_t>(text.substr(0, comma), "--t"));
        if (values.back() <= 0) { throw std::invalid_argument("--t: values must be positive"); }
        text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
    }
    if (values.empty()) { throw std::invalid_argument("--t: empty list"); }
    return values;
}

Options parse_args(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto next = [&]() -> std::string_view {
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value for " + std::string(arg));
            }
            return argv[++i];
        };
        if (arg == "--suite") {
            if (next() != "deepseek_v4_1_flash") {
                throw std::invalid_argument("--suite must be deepseek_v4_1_flash");
            }
            opt.suite = true;
        } else if (arg == "--embedding") {
            opt.embedding = true;
        } else if (arg == "--table") {
            const std::string_view table = next();
            if (table != "host" && table != "device") {
                throw std::invalid_argument("--table must be host or device");
            }
            opt.host_table = table == "host";
        } else if (arg == "--qtype") {
            const std::string_view q = next();
            if (q == "q5k") {
                opt.problem.qtype = QType::GGML_Q5_K;
            } else if (q == "w8") {
                opt.problem.qtype = QType::W8G32_F16S;
            } else {
                throw std::invalid_argument("--qtype must be q5k or w8");
            }
        } else if (arg == "--n") {
            opt.problem.n = parse_number<std::int32_t>(next(), "--n");
        } else if (arg == "--k") {
            opt.problem.k = parse_number<std::int32_t>(next(), "--k");
        } else if (arg == "--groups") {
            opt.problem.groups = parse_number<std::int32_t>(next(), "--groups");
        } else if (arg == "--t") {
            opt.tokens = parse_list(next());
        } else if (arg == "--out") {
            const std::string_view out = next();
            if (out != "bf16" && out != "fp32") { throw std::invalid_argument("--out: bf16|fp32"); }
            opt.out = out == "fp32" ? DType::FP32 : DType::BF16;
        } else if (arg == "--i8g32-output") {
            const std::string_view mode = next();
            if (mode == "separate") {
                opt.quantization = OutputQuantization::Separate;
            } else if (mode == "epilogue") {
                opt.quantization = OutputQuantization::Epilogue;
            } else {
                throw std::invalid_argument("--i8g32-output: separate|epilogue");
            }
        } else if (arg == "--graph-chain") {
            opt.graph_chain = parse_number<int>(next(), "--graph-chain");
            if (opt.graph_chain <= 0) { throw std::invalid_argument("--graph-chain must be > 0"); }
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    if (!opt.suite && !opt.embedding && (opt.problem.n <= 0 || opt.problem.k <= 0)) {
        throw std::invalid_argument("select --suite, --embedding, or --qtype/--n/--k");
    }
    if (opt.quantization != OutputQuantization::None &&
        (opt.embedding || opt.suite || opt.problem.qtype != QType::GGML_Q5_K ||
         opt.problem.n != 8192 || opt.problem.k != 4096 || opt.problem.groups != 8)) {
        throw std::invalid_argument("--i8g32-output requires the grouped Q5_K projection");
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options opt   = parse_args(argc, argv);
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        DeviceBuffer flush(kFlushBytes);
        if (opt.embedding) {
            run_embedding(opt, flush, stream);
        } else if (opt.suite) {
            for (const Problem& p : kSuite) { run_projection(p, opt, flush, stream); }
        } else {
            run_projection(opt.problem, opt, flush, stream);
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_s8_a8_bench: %s\n", error.what());
        return 2;
    }
}
