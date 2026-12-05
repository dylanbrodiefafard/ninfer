// Public-Op benchmark for the single-parent GDN input-projection contract: the NVFP4 or FP8 parent
// [16384,5120] or [16384,2560], or the FP8 Qwen4 parent [12288,2048] (--hidden 2048). Production
// dispatch is owned exclusively by gdn_input_proj().

#include "ninfer/ops/gdn_input_proj.h"

#include "core/device.h"
#include "ninfer/ops/a4_activation.h"
#include "ninfer_bench_common.h"
#include "quantized_weight.cuh"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::size_t kFlushBytes         = std::size_t{256} << 20;
constexpr double kRtx5090DramGBs          = 1792.0;
constexpr double kRtx5090SustainedReadGBs = 1674.5;

enum class CacheMode : std::uint8_t { Cold, Warm, Both };
enum class CacheState : std::uint8_t { Cold, Warm };

struct Options {
    QType format                   = QType::NVFP4;
    std::int32_t hidden            = 5120;
    ops::LinearPolicy nvfp4_policy = ops::LinearPolicy::AllowA4;
    ops::LinearPolicy fp8_policy   = ops::LinearPolicy::A16Only;
    CacheMode cache                = CacheMode::Cold;
    std::vector<std::int32_t> tokens{1, 2, 4, 8, 12, 16, 32, 64, 128, 256, 512, 1024};
    bool tokens_explicit = false;
    int warmup           = 5;
    int repeat           = 30;
    bool profile         = false;
    std::string csv_out;
};

struct Result {
    const char* format;
    std::int32_t hidden;
    const char* policy;
    std::int32_t tokens;
    CacheState cache;
    std::size_t workspace_bytes;
    std::uint64_t logical_bytes;
    double useful_flops;
    bench::ColdTiming timing;
};

[[noreturn]] void usage(const char* message) {
    std::fprintf(stderr,
                 "error: %s\n"
                 "usage: ninfer_gdn_input_proj_bench "
                 "[--format nvfp4|fp8] [--hidden 5120|2560|2048] [--nvfp4-policy a16|a4] "
                 "[--fp8-policy a16|a8] "
                 "[--tokens T,...] [--cache cold|warm|both] [--warmup N] [--repeat N] "
                 "[--profile] [--csv-out PATH]\n",
                 message);
    std::exit(2);
}

std::int32_t parse_i32(std::string_view text, std::int32_t minimum, std::int32_t maximum,
                       const char* flag) {
    const std::string value(text);
    errno             = 0;
    char* end         = nullptr;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (errno != 0 || end == value.c_str() || *end != '\0' || parsed < minimum ||
        parsed > maximum) {
        usage(flag);
    }
    return static_cast<std::int32_t>(parsed);
}

std::vector<std::int32_t> parse_list(const char* text, const char* flag) {
    std::vector<std::int32_t> result;
    std::string_view remaining(text);
    while (!remaining.empty()) {
        const std::size_t comma     = remaining.find(',');
        const std::string_view item = remaining.substr(0, comma);
        if (item.empty()) { usage(flag); }
        result.push_back(parse_i32(item, 1, std::numeric_limits<std::int32_t>::max(), flag));
        if (comma == std::string_view::npos) { break; }
        remaining.remove_prefix(comma + 1);
    }
    if (result.empty()) { usage(flag); }
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto next = [&](const char* flag) -> const char* {
            if (++index == argc) { usage(flag); }
            return argv[index];
        };
        if (argument == "--format") {
            const std::string_view value(next("--format requires a value"));
            if (value == "nvfp4")
                options.format = QType::NVFP4;
            else if (value == "fp8")
                options.format = QType::FP8_E4M3FN_ROW_BF16S;
            else
                usage("--format expects nvfp4 or fp8");
        } else if (argument == "--hidden") {
            options.hidden = parse_i32(next("--hidden requires a value"), 2048, 5120, "--hidden");
            if (options.hidden != 2048 && options.hidden != 2560 && options.hidden != 5120) {
                usage("--hidden expects 5120, 2560 or 2048");
            }
        } else if (argument == "--fp8-policy") {
            const std::string_view value(next("--fp8-policy requires a value"));
            if (value == "a16")
                options.fp8_policy = ops::LinearPolicy::A16Only;
            else if (value == "a8")
                options.fp8_policy = ops::LinearPolicy::AllowA8;
            else
                usage("--fp8-policy expects a16 or a8");
        } else if (argument == "--nvfp4-policy") {
            const std::string_view value(next("--nvfp4-policy requires a value"));
            if (value == "a16")
                options.nvfp4_policy = ops::LinearPolicy::A16Only;
            else if (value == "a4")
                options.nvfp4_policy = ops::LinearPolicy::AllowA4;
            else
                usage("--nvfp4-policy expects a16 or a4");
        } else if (argument == "--tokens") {
            options.tokens          = parse_list(next("--tokens requires a value"), "--tokens");
            options.tokens_explicit = true;
        } else if (argument == "--cache") {
            const std::string_view value(next("--cache requires a value"));
            if (value == "cold")
                options.cache = CacheMode::Cold;
            else if (value == "warm")
                options.cache = CacheMode::Warm;
            else if (value == "both")
                options.cache = CacheMode::Both;
            else
                usage("--cache expects cold, warm, or both");
        } else if (argument == "--warmup") {
            options.warmup = parse_i32(next("--warmup requires a value"), 0, 10000, "--warmup");
        } else if (argument == "--repeat") {
            options.repeat = parse_i32(next("--repeat requires a value"), 1, 10000, "--repeat");
        } else if (argument == "--profile") {
            options.profile = true;
        } else if (argument == "--csv-out") {
            options.csv_out = next("--csv-out requires a path");
        } else if (argument == "--help" || argument == "-h") {
            usage("help");
        } else {
            usage("unknown argument");
        }
    }
    // NVFP4 [16384,5120] A16 is registered only below the W4A4 cutover: the default sweep keeps
    // those widths and an explicit wider T is a usage error.
    if (options.format == QType::NVFP4 && options.hidden == 5120 &&
        options.nvfp4_policy == ops::LinearPolicy::A16Only) {
        const auto too_wide = [](std::int32_t tokens) {
            return tokens >= ops::kA4GdnInputMinTokens;
        };
        if (!options.tokens_explicit) {
            std::erase_if(options.tokens, too_wide);
        } else if (std::any_of(options.tokens.begin(), options.tokens.end(), too_wide)) {
            const std::string message = "--nvfp4-policy a16 admits only T < " +
                                        std::to_string(ops::kA4GdnInputMinTokens) +
                                        ", below the W4A4 cutover";
            usage(message.c_str());
        }
    }
    if (options.hidden == ops::kQwen4GdnInput.input_rows &&
        options.format != QType::FP8_E4M3FN_ROW_BF16S) {
        usage("--hidden 2048 (Qwen4) is registered only for --format fp8");
    }
    if (options.profile && (options.tokens.size() != 1 || options.cache == CacheMode::Both)) {
        usage("--profile requires one T and one cache state");
    }
    return options;
}

const char* cache_name(CacheState cache) { return cache == CacheState::Cold ? "cold" : "warm"; }

const char* policy_name(ops::LinearPolicy policy) {
    switch (policy) {
    case ops::LinearPolicy::A16Only:
        return "a16";
    case ops::LinearPolicy::AllowA8:
        return "a8";
    case ops::LinearPolicy::AllowA4:
        return "a4";
    }
    return "unknown";
}

template <class Launch>
bench::ColdTiming measure_public(Launch&& launch, CacheState cache, DeviceBuffer& flush,
                                 cudaStream_t stream, int warmup, int repeat) {
    return cache == CacheState::Cold
               ? bench::measure_cold_launch(std::forward<Launch>(launch), flush, stream, warmup,
                                            repeat)
               : bench::measure_launch(std::forward<Launch>(launch), stream, warmup, repeat);
}

template <class Launch>
void profile_public(Launch&& launch, const char* format, const char* policy, CacheState cache,
                    DeviceBuffer& flush, cudaStream_t stream, int warmup) {
    for (int index = 0; index < warmup; ++index) { launch(stream); }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (cache == CacheState::Cold) {
        bench::flush_l2(flush, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    std::printf("PROFILE entry=gdn_input_proj format=%s policy=%s dispatch=public cache=%s\n",
                format, policy, cache_name(cache));
    std::fflush(stdout);
    CUDA_CHECK(cudaProfilerStart());
    launch(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaProfilerStop());
}

std::uint64_t tensor_bytes(std::int32_t rows, std::int32_t tokens) {
    return static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(tokens) * 2ULL;
}

void report(const Result& result) {
    const double seconds = result.timing.median_us * 1.0e-6;
    const double gbps    = static_cast<double>(result.logical_bytes) / seconds / 1.0e9;
    const double tflops  = result.useful_flops / seconds / 1.0e12;
    std::printf("entry=gdn_input_proj format=%-6s K=%4d policy=%-3s cache=%-4s T=%4d "
                "workspace=%9zu median=%9.3f us min=%9.3f us p95=%9.3f us "
                "logical=%8.1f GB/s (%5.1f%% of %.0f, %5.1f%% of %.1f sustained) "
                "math=%8.2f TFLOP/s\n",
                result.format, result.hidden, result.policy, cache_name(result.cache),
                result.tokens, result.workspace_bytes, result.timing.median_us,
                result.timing.min_us, result.timing.p95_us, gbps, gbps / kRtx5090DramGBs * 100.0,
                kRtx5090DramGBs, gbps / kRtx5090SustainedReadGBs * 100.0, kRtx5090SustainedReadGBs,
                tflops);
}

void append_result(std::vector<Result>& results, const char* format, std::int32_t hidden,
                   const char* policy, std::int32_t tokens, CacheState cache,
                   std::size_t workspace_bytes, std::uint64_t logical_bytes, double useful_flops,
                   bench::ColdTiming timing) {
    Result result{format,          hidden,        policy,       tokens, cache,
                  workspace_bytes, logical_bytes, useful_flops, timing};
    report(result);
    results.push_back(result);
}

template <class WorkspaceCapacity, class Launch>
void measure_points(const Options& options, const char* format, const char* policy,
                    std::int32_t hidden, std::int32_t output_rows, std::uint64_t weight_bytes,
                    WorkspaceCapacity&& workspace_capacity, Launch&& make_launch,
                    DeviceBuffer& flush, cudaStream_t stream, std::vector<Result>& results) {
    const CacheState profile_cache =
        options.cache == CacheMode::Cold ? CacheState::Cold : CacheState::Warm;
    for (const std::int32_t tokens : options.tokens) {
        auto launch                       = make_launch(tokens);
        const std::size_t workspace_bytes = workspace_capacity(tokens);
        if (options.profile) {
            profile_public(launch, format, policy, profile_cache, flush, stream, options.warmup);
            continue;
        }
        const std::uint64_t logical =
            weight_bytes + tensor_bytes(hidden, tokens) + tensor_bytes(output_rows, tokens);
        const double flops = 2.0 * static_cast<double>(output_rows) * hidden * tokens;
        for (const CacheState cache : {CacheState::Cold, CacheState::Warm}) {
            if ((options.cache == CacheMode::Cold && cache != CacheState::Cold) ||
                (options.cache == CacheMode::Warm && cache != CacheState::Warm)) {
                continue;
            }
            append_result(
                results, format, hidden, policy, tokens, cache, workspace_bytes, logical, flops,
                measure_public(launch, cache, flush, stream, options.warmup, options.repeat));
        }
    }
}

void run_parent(const Options& options, DeviceBuffer& flush, cudaStream_t stream,
                std::vector<Result>& results) {
    const ops::GdnInputGeometry& layout =
        options.hidden == ops::kQwen4GdnInput.input_rows       ? ops::kQwen4GdnInput
        : options.hidden == ops::kFlashNextGdnInput.input_rows ? ops::kFlashNextGdnInput
                                                               : ops::k27bGdnInput;
    const std::int32_t kQkvRows    = layout.channels();
    const std::int32_t kZRows      = layout.z_rows;
    const std::int32_t kOutputRows = layout.parent_rows();
    const std::int32_t hidden      = options.hidden;
    const bool fp8                 = options.format == QType::FP8_E4M3FN_ROW_BF16S;
    const ops::LinearPolicy policy = fp8 ? options.fp8_policy : options.nvfp4_policy;
    const std::int32_t max_tokens = *std::max_element(options.tokens.begin(), options.tokens.end());
    bench::PackedQuantizedWeight parent = fp8 ? bench::make_fp8_weight(kOutputRows, hidden)
                                              : bench::make_nvfp4_weight(kOutputRows, hidden);
    const std::size_t maximum_workspace = ops::gdn_input_proj_workspace_capacity_bytes(
        options.format, kOutputRows, hidden, policy, max_tokens, max_tokens);
    WorkspaceArena workspace(std::max<std::size_t>(maximum_workspace, 256));
    DeviceBuffer input = bench::make_bf16(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer qkv(static_cast<std::size_t>(kQkvRows) * max_tokens * 2);
    DeviceBuffer z(static_cast<std::size_t>(kZRows) * max_tokens * 2);
    const auto make_launch = [&](std::int32_t tokens) {
        return [&, tokens](cudaStream_t launch_stream) {
            Tensor x(input.p, DType::BF16, {hidden, tokens});
            Tensor tqkv(qkv.p, DType::BF16, {kQkvRows, tokens});
            Tensor tz(z.p, DType::BF16, {kZRows, tokens});
            ops::gdn_input_proj(x, parent.weight, tqkv, tz, policy, workspace, launch_stream);
        };
    };
    const auto workspace_capacity = [&](std::int32_t tokens) {
        return ops::gdn_input_proj_workspace_capacity_bytes(options.format, kOutputRows, hidden,
                                                            policy, tokens, tokens);
    };
    measure_points(options, fp8 ? "fp8" : "nvfp4", policy_name(policy), hidden, kOutputRows,
                   parent.model_weight_bytes(), workspace_capacity, make_launch, flush, stream,
                   results);
}

void write_csv(const Options& options, const std::vector<Result>& results) {
    if (options.csv_out.empty()) { return; }
    const std::filesystem::path path(options.csv_out);
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    std::ofstream output(path);
    if (!output) { throw std::runtime_error("failed to open CSV output"); }
    output << "entry,format,K,policy,cache,T,workspace_bytes,logical_bytes,useful_flops,"
              "median_us,min_us,p95_us\n";
    for (const Result& result : results) {
        output << "gdn_input_proj," << result.format << ',' << result.hidden << ',' << result.policy
               << ',' << cache_name(result.cache) << ',' << result.tokens << ','
               << result.workspace_bytes << ',' << result.logical_bytes << ','
               << result.useful_flops << ',' << result.timing.median_us << ','
               << result.timing.min_us << ',' << result.timing.p95_us << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::printf("SKIP: no usable CUDA device\n");
            return 0;
        }
        const Options options = parse_options(argc, argv);
        cudaStream_t stream   = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        DeviceBuffer flush(kFlushBytes);
        std::vector<Result> results;

        run_parent(options, flush, stream, results);

        write_csv(options, results);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_gdn_input_proj_bench: %s\n", error.what());
        return 1;
    }
}
