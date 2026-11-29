// Public-Op benchmark for index_select and sparse_mqa_attention at the DeepSeek-V4.1-Flash
// geometry (include/ninfer/ops/sparse_mqa.h), for decode and verification widths.
//
// State: B lanes of context C, each with a full sliding-window ring and two compressed sources
// with their own physical pages: ratio 2 (C / 2 rows, the source of layers 2, 8 and 14) and
// ratio 1 (C rows, layer 20). Rows hold valid random codes. Lane b's W columns sit at positions
// [C - W, C), so T = B W.
//
// Cases (each the layer role it times):
//   index full     Full over the ratio-2 source (layers 2, 8, 14);
//   index pool     FullWithPool over the ratio-1 source (layer 20);
//   index masked   PoolMasked over the ratio-1 source with layer 20's pool (layers 24-36);
//   attn select    the window plus the 512 rows layer 20 selected (every compressed layer);
//   attn window    the window alone (layers 0, 1).
//
// Timing: a CUDA graph of N back-to-back calls of one case. "warm" is the graph time over N
// (state resident in L2 where it fits, as in a loop of one layer). "cold" flushes L2 with a
// 256 MiB memset before every call and subtracts a graph of N flushes alone, which is the
// decode-round condition: the weights stream between two layers' attention calls. Medians over
// the repeats.

#include "ninfer/ops/i8g32_activation.h"
#include "ninfer/ops/sparse_mqa.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string_view>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::size_t kFlushBytes     = std::size_t{256} << 20;
constexpr std::int32_t kSwaRowBytes   = 528;
constexpr std::int32_t kMainRowBytes  = 288;
constexpr std::int32_t kCodeRowBytes  = 64;
constexpr std::int32_t kScaleRowBytes = 4;
constexpr int kCallsPerGraph          = 20;

struct Options {
    std::vector<std::int32_t> contexts{4096, 32768, 131072, 1048576};
    std::vector<std::int32_t> widths{1, 2, 4, 6};
    std::vector<std::int32_t> lanes{1};
    bool index     = true;
    bool attention = true;
    int repeat     = 15;
};

[[noreturn]] void usage(const char* message) {
    std::fprintf(stderr,
                 "error: %s\n"
                 "usage: ninfer_sparse_mqa_bench [--context C,...] [--width W,...] [--lanes B,...]"
                 " [--op index|attention|all] [--repeat N]\n",
                 message);
    std::exit(2);
}

std::vector<std::int32_t> parse_list(std::string_view text, const char* flag) {
    std::vector<std::int32_t> values;
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        values.push_back(bench::parse_number<std::int32_t>(text.substr(0, comma), flag));
        if (comma == std::string_view::npos) { break; }
        text.remove_prefix(comma + 1);
    }
    if (values.empty()) { usage(flag); }
    return values;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        const auto next = [&](const char* flag) -> std::string_view {
            if (++index == argc) { usage(flag); }
            return argv[index];
        };
        if (argument == "--context") {
            options.contexts = parse_list(next("--context requires a value"), "--context");
        } else if (argument == "--width") {
            options.widths = parse_list(next("--width requires a value"), "--width");
        } else if (argument == "--lanes") {
            options.lanes = parse_list(next("--lanes requires a value"), "--lanes");
        } else if (argument == "--op") {
            const std::string_view value = next("--op requires a value");
            options.index                = value == "index" || value == "all";
            options.attention            = value == "attention" || value == "all";
            if (!options.index && !options.attention) {
                usage("--op expects index, attention, or all");
            }
        } else if (argument == "--repeat") {
            options.repeat =
                bench::parse_number<int>(next("--repeat requires a value"), "--repeat");
        } else {
            usage("unknown argument");
        }
    }
    for (const std::int32_t context : options.contexts) {
        if (context < 256 || context > (1 << 24) || context % ops::kCompressedPageTokens != 0) {
            usage("--context values must be multiples of 64 in [256, 2^24]");
        }
    }
    for (const std::int32_t width : options.widths) {
        if (width < 1 || width > 128) { usage("--width values must be in [1, 128]"); }
    }
    for (const std::int32_t lanes : options.lanes) {
        if (lanes < 1 || lanes > 12) { usage("--lanes values must be in [1, 12]"); }
    }
    if (options.repeat < 1) { usage("--repeat must be positive"); }
    return options;
}

__device__ __forceinline__ std::uint32_t mix(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33;
    return static_cast<std::uint32_t>(x);
}

enum class Fill : std::uint8_t { E4M3Row, MainRow, Codes, Ue8m0Scales };

// Fills `rows` rows of `row_bytes` (at `pitch`) with valid random codes of `fill`.
__global__ void fill_rows_kernel(std::uint8_t* data, std::int64_t rows, std::int32_t row_bytes,
                                 std::int64_t pitch, Fill fill, std::uint64_t seed) {
    const std::int64_t total = rows * row_bytes;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t row  = i / row_bytes;
        const std::int32_t byte = static_cast<std::int32_t>(i % row_bytes);
        const std::uint32_t r   = mix(seed + static_cast<std::uint64_t>(i));
        std::uint8_t value      = 0;
        switch (fill) {
        case Fill::E4M3Row: // 512 E4M3 codes (|x| < 2), then 16 UE8M0 scales near 1
            value = byte < 512 ? static_cast<std::uint8_t>((r & 0x87U) | 0x30U)
                               : static_cast<std::uint8_t>(124U + (r & 3U));
            break;
        case Fill::MainRow: // 256 bytes of E2M1 pairs, then 32 E4M3 scales in [0.5, 1)
            value = byte < 256 ? static_cast<std::uint8_t>(r)
                               : static_cast<std::uint8_t>(0x30U | (r & 7U));
            break;
        case Fill::Codes:
            value = static_cast<std::uint8_t>(r);
            break;
        case Fill::Ue8m0Scales:
            value = static_cast<std::uint8_t>(124U + (r & 3U));
            break;
        }
        data[row * pitch + byte] = value;
    }
}

void fill_rows(void* data, std::int64_t rows, std::int32_t row_bytes, std::int64_t pitch, Fill fill,
               std::uint64_t seed) {
    fill_rows_kernel<<<1024, 256, 0, cudaStreamLegacy>>>(static_cast<std::uint8_t*>(data), rows,
                                                         row_bytes, pitch, fill, seed);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void fill_float_kernel(float* data, std::int64_t count, float low, float high,
                                  std::uint64_t seed) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float unit =
            static_cast<float>(mix(seed + static_cast<std::uint64_t>(i)) >> 8) * 0x1p-24F;
        data[i] = low + (high - low) * unit;
    }
}

DeviceBuffer random_floats(std::int64_t count, float low, float high, std::uint64_t seed) {
    DeviceBuffer buffer(static_cast<std::size_t>(count) * 4);
    fill_float_kernel<<<256, 256, 0, cudaStreamLegacy>>>(static_cast<float*>(buffer.p), count, low,
                                                         high, seed);
    CUDA_CHECK(cudaGetLastError());
    return buffer;
}

__global__ void float_to_bf16_kernel(const float* in, std::uint16_t* out, std::int64_t count) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[i] = static_cast<std::uint16_t>(__float_as_uint(in[i]) >> 16);
    }
}

DeviceBuffer upload_i32(const std::vector<std::int32_t>& values) {
    DeviceBuffer buffer(values.size() * 4);
    buffer.copy_from_host(values.data(), buffer.bytes);
    return buffer;
}

// One compressed source of `lanes` lanes, each with its own contiguous physical pages.
struct Source {
    std::int32_t ratio = 1;
    DeviceBuffer main;
    DeviceBuffer codes;
    DeviceBuffer scales;
    DeviceBuffer tables;
    ops::CompressedKvState state;

    Source(std::int32_t ratio_value, std::int32_t context, std::int32_t lanes, std::uint64_t seed)
        : ratio(ratio_value) {
        const std::int32_t rows_per_page = ops::kCompressedPageTokens / ratio;
        const std::int32_t logical       = context / ops::kCompressedPageTokens;
        const std::int64_t pages         = static_cast<std::int64_t>(logical) * lanes;
        const std::int64_t rows          = pages * rows_per_page;
        main   = DeviceBuffer(static_cast<std::size_t>(rows) * kMainRowBytes);
        codes  = DeviceBuffer(static_cast<std::size_t>(rows) * kCodeRowBytes);
        scales = DeviceBuffer(static_cast<std::size_t>(rows) * kScaleRowBytes);
        fill_rows(main.p, rows, kMainRowBytes, kMainRowBytes, Fill::MainRow, seed);
        fill_rows(codes.p, rows, kCodeRowBytes, kCodeRowBytes, Fill::Codes, seed + 1);
        fill_rows(scales.p, rows, kScaleRowBytes, kScaleRowBytes, Fill::Ue8m0Scales, seed + 2);
        std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
        for (std::int64_t i = 0; i < pages; ++i) {
            table[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(i);
        }
        tables = upload_i32(table);
        state  = ops::CompressedKvState{
            ratio,
            Tensor(main.p, DType::U8,
                   {kMainRowBytes, rows_per_page, static_cast<std::int32_t>(pages)}),
            Tensor(codes.p, DType::U8,
                   {kCodeRowBytes, rows_per_page, static_cast<std::int32_t>(pages)}),
            Tensor(scales.p, DType::U8,
                   {kScaleRowBytes, rows_per_page, static_cast<std::int32_t>(pages)}),
            Tensor(tables.p, DType::I32, {logical, lanes}),
        };
    }
};

class Stream {
public:
    Stream() { CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }

    ~Stream() { cudaStreamDestroy(stream_); }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

struct Timing {
    double warm_us = 0.0;
    double cold_us = 0.0;
};

template <class Call>
Timing measure(const Call& call, DeviceBuffer& flush, int repeat, cudaStream_t stream) {
    bench::TimedGraph warm;
    warm.capture(stream, [&](cudaStream_t s) {
        for (int i = 0; i < kCallsPerGraph; ++i) { call(s); }
    });
    bench::TimedGraph cold;
    cold.capture(stream, [&](cudaStream_t s) {
        for (int i = 0; i < kCallsPerGraph; ++i) {
            bench::flush_l2(flush, s);
            call(s);
        }
    });
    bench::TimedGraph flushes;
    flushes.capture(stream, [&](cudaStream_t s) {
        for (int i = 0; i < kCallsPerGraph; ++i) { bench::flush_l2(flush, s); }
    });
    const double w = bench::measure_graph(warm, stream, 2, repeat).median_us;
    const double c = bench::measure_graph(cold, stream, 2, repeat).median_us;
    const double f = bench::measure_graph(flushes, stream, 2, repeat).median_us;
    return {w / kCallsPerGraph, (c - f) / kCallsPerGraph};
}

void print_row(const char* op, std::int32_t context, std::int32_t lanes, std::int32_t width,
               const Timing& t) {
    std::printf("%-13s C=%8d B=%2d W=%3d T=%3d  warm=%8.2f us  cold=%8.2f us\n", op, context, lanes,
                width, lanes * width, t.warm_us, t.cold_us);
}

void run_context(const Options& options, std::int32_t context, std::int32_t lanes,
                 DeviceBuffer& flush, cudaStream_t stream) {
    const Source ratio2(2, context, lanes, 0x1000);
    const Source ratio1(1, context, lanes, 0x2000);
    DeviceBuffer ring_rows(static_cast<std::size_t>(kSwaRowBytes) * ops::kSwaRingSlots * lanes);
    fill_rows(ring_rows.p, static_cast<std::int64_t>(ops::kSwaRingSlots) * lanes, kSwaRowBytes,
              kSwaRowBytes, Fill::E4M3Row, 0x3000);
    ops::SwaRing ring{Tensor(ring_rows.p, DType::U8, {kSwaRowBytes, ops::kSwaRingSlots, lanes})};
    const DeviceBuffer sinks = random_floats(ops::kSparseMqaHeads, -1.0F, 1.0F, 0x4000);
    // The fills ran on the legacy stream; the timed stream does not synchronize with it.
    CUDA_CHECK(cudaDeviceSynchronize());

    for (const std::int32_t width : options.widths) {
        const std::int32_t columns = lanes * width;
        std::vector<std::int32_t> positions(static_cast<std::size_t>(columns));
        std::vector<std::int32_t> owners(static_cast<std::size_t>(columns));
        for (std::int32_t b = 0; b < lanes; ++b) {
            for (std::int32_t w = 0; w < width; ++w) {
                positions[static_cast<std::size_t>(b * width + w)] = context - width + w;
                owners[static_cast<std::size_t>(b * width + w)]    = b;
            }
        }
        const DeviceBuffer dpositions = upload_i32(positions);
        const DeviceBuffer downers    = upload_i32(owners);
        const Tensor pos_t(dpositions.p, DType::I32, {columns});
        const Tensor lane_t(downers.p, DType::I32, {columns});
        const DeviceBuffer query =
            random_floats(static_cast<std::int64_t>(128) * ops::kIndexHeads * columns, -1.0F, 1.0F,
                          0x5000 + width);
        const DeviceBuffer weights = random_floats(
            static_cast<std::int64_t>(ops::kIndexHeads) * columns, -1.0F, 1.0F, 0x6000 + width);
        const Tensor query_t(query.p, DType::FP32, {128, ops::kIndexHeads, columns});
        CUDA_CHECK(cudaDeviceSynchronize());
        const Tensor weights_t(weights.p, DType::FP32, {ops::kIndexHeads, columns});
        DeviceBuffer topk(static_cast<std::size_t>(ops::kIndexTopK) * columns * 4);
        DeviceBuffer topk2(static_cast<std::size_t>(ops::kIndexTopK) * columns * 4);
        DeviceBuffer pool(static_cast<std::size_t>(ops::kCandidateBlocks) * columns * 4);
        Tensor topk_t(topk.p, DType::I32, {ops::kIndexTopK, columns});
        Tensor topk2_t(topk2.p, DType::I32, {ops::kIndexTopK, columns});
        Tensor pool_t(pool.p, DType::I32, {ops::kCandidateBlocks, columns});
        Tensor none;

        WorkspaceArena workspace(std::max(
            {ops::index_select_workspace_bytes(columns, ratio2.state, ops::IndexSelectMode::Full),
             ops::index_select_workspace_bytes(columns, ratio1.state,
                                               ops::IndexSelectMode::FullWithPool),
             ops::index_select_workspace_bytes(columns, ratio1.state,
                                               ops::IndexSelectMode::PoolMasked),
             std::size_t{256}}));
        // Layer 20 first: its pool feeds the masked case and its selection feeds attention.
        const auto index_pool = [&](cudaStream_t s) {
            ops::index_select(query_t, weights_t, pos_t, lane_t, ratio1.state,
                              ops::TailRope::Theta160000Yarn16, ops::IndexSelectMode::FullWithPool,
                              none, topk_t, pool_t, workspace, s);
        };
        index_pool(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (options.index) {
            const auto index_full = [&](cudaStream_t s) {
                ops::index_select(query_t, weights_t, pos_t, lane_t, ratio2.state,
                                  ops::TailRope::Theta160000Yarn16, ops::IndexSelectMode::Full,
                                  none, topk2_t, none, workspace, s);
            };
            const auto index_masked = [&](cudaStream_t s) {
                ops::index_select(query_t, weights_t, pos_t, lane_t, ratio1.state,
                                  ops::TailRope::Theta160000Yarn16,
                                  ops::IndexSelectMode::PoolMasked, pool_t, topk2_t, none,
                                  workspace, s);
            };
            print_row("index full", context, lanes, width,
                      measure(index_full, flush, options.repeat, stream));
            print_row("index pool", context, lanes, width,
                      measure(index_pool, flush, options.repeat, stream));
            print_row("index masked", context, lanes, width,
                      measure(index_masked, flush, options.repeat, stream));
        }
        if (options.attention) {
            const DeviceBuffer qf = random_floats(
                static_cast<std::int64_t>(ops::kSparseMqaHeadDim) * ops::kSparseMqaHeads * columns,
                -1.0F, 1.0F, 0x7000 + width);
            DeviceBuffer q(qf.bytes / 2);
            float_to_bf16_kernel<<<256, 256, 0, cudaStreamLegacy>>>(
                static_cast<const float*>(qf.p), static_cast<std::uint16_t*>(q.p),
                static_cast<std::int64_t>(qf.bytes / 4));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            const Tensor q_t(q.p, DType::BF16,
                             {ops::kSparseMqaHeadDim, ops::kSparseMqaHeads, columns});
            const Tensor sinks_t(sinks.p, DType::FP32, {ops::kSparseMqaHeads});
            constexpr std::int32_t kGroups = ops::kSparseMqaHeads * ops::kSparseMqaHeadDim / 32;
            DeviceBuffer codes(static_cast<std::size_t>(32) * columns * kGroups);
            DeviceBuffer params(static_cast<std::size_t>(8) * columns * kGroups);
            ops::I8G32Activation out{Tensor(codes.p, DType::I8, {32, columns, kGroups}),
                                     Tensor(params.p, DType::FP32, {2, columns, kGroups})};
            const ops::SparseMqaSelection selection{&ratio1.state, topk_t};
            WorkspaceArena attention_workspace(std::max<std::size_t>(
                ops::sparse_mqa_attention_workspace_bytes(columns, ops::kIndexTopK), 256));
            const auto attn_select = [&](cudaStream_t s) {
                ops::sparse_mqa_attention(q_t, pos_t, lane_t, ring, nullptr, &selection, sinks_t,
                                          ops::TailRope::Theta160000Yarn16, out,
                                          attention_workspace, s);
            };
            const auto attn_window = [&](cudaStream_t s) {
                ops::sparse_mqa_attention(q_t, pos_t, lane_t, ring, nullptr, nullptr, sinks_t,
                                          ops::TailRope::Theta10000, out, attention_workspace, s);
            };
            print_row("attn select", context, lanes, width,
                      measure(attn_select, flush, options.repeat, stream));
            print_row("attn window", context, lanes, width,
                      measure(attn_window, flush, options.repeat, stream));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        bench::print_device_caps("ninfer_sparse_mqa_bench");
        DeviceBuffer flush(kFlushBytes);
        const Stream stream;
        for (const std::int32_t lanes : options.lanes) {
            for (const std::int32_t context : options.contexts) {
                run_context(options, context, lanes, flush, stream.get());
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_sparse_mqa_bench: %s\n", error.what());
        return 1;
    }
    return 0;
}
