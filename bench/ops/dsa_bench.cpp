// Public-Op benchmark for dsa_index_select, dsa_row_fetch and dsa_selected_attention at Mistral 5
// Nano's DSA geometry (16 query heads of width 256 over one FP8 KV head; a 4x128 FP8 lightning
// indexer with per-token keys and a top-2048 selection). A paged state of B lanes of capacity C =
// context each, its 64-token pages in a shuffled physical order, is filled through lane-batched
// dsa_state_append calls; every lane's W queries occupy its last W slots [C-W, C), so every query
// sees a prefix of at least C-W+1 tokens (decode W=1, MTP verification W=4, prefill chunks W=1024
// and W=4096 at B=1). Attention consumes the selection the select Op produced, so its gather
// locality is the real one. As in the Program, the K|V codes are pinned host memory; widths up to 4
// attend from the lanes' row caches and wider ones from a device window of the whole lane. The
// fetch is timed from an empty cache, so it brings in every selected row: an upper bound of a
// round's fetch.
//
// Each Op call is captured in a CUDA graph and timed cold: a 256 MiB L2 flush precedes every
// replay. Bandwidth is the contract's compulsory bytes over the median time against the
// 1674.5 GB/s sustained-read roof:
//   select     the stored index key (128 code bytes and one scale byte) of every token of the
//              longest prefix of each lane when some query ranks, the head weights, each query's
//              index query, indexer input and selected-id output;
//   attention  the K and V code rows and scale bytes of every listed slot, per query (no dedupe
//              across queries, so prefill figures are an upper bound of DRAM traffic), q and out;
//   fetch      the K|V row of every distinct selected slot of each lane, over the bus.
// TFLOP/s counts the useful work: select 2*4*128 per ranked (query, visible token); attention
// 4*256 per (query, query head, listed slot) for QK^T and PV.

#include "ninfer/ops/dsa.h"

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
#include <set>
#include <string_view>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::int32_t kHeadDim      = ops::kDsaHeadDim;
constexpr std::int32_t kQueryHeads   = ops::kDsaQueryHeads;
constexpr std::int32_t kKvGroups     = ops::kDsaKvGroups;
constexpr std::int32_t kIndexDim     = ops::kDsaIndexHeadDim;
constexpr std::int32_t kIndexHeads   = ops::kDsaIndexHeads;
constexpr std::int32_t kInputDim     = ops::kDsaIndexInputDim;
constexpr std::int32_t kTopK         = ops::kDsaTopK;
constexpr std::int32_t kPageTokens   = ops::kDsaPageTokens;
constexpr std::int32_t kCachedRows   = ops::kDsaMaximumFetch;
constexpr std::int32_t kFetchWidth   = ops::kDsaMaximumFetch / ops::kDsaTopK;
constexpr std::int32_t kAppendChunk  = 16384;
constexpr std::size_t kFlushBytes    = std::size_t{256} << 20;
constexpr double kDramRoofGBs        = 1674.5;
constexpr double kAutoRepeatBudgetUs = 300000.0;
constexpr int kAutoRepeatMinimum     = 3;
constexpr int kAutoRepeatMaximum     = 50;
// Bytes of one stored token: K and V code rows and scale bytes, then the index key and scale.
constexpr double kKvRowBytes    = 2.0 * (kHeadDim + kKvGroups);
constexpr double kIndexRowBytes = kIndexDim + 1.0;

struct Options {
    std::vector<std::int32_t> contexts{32768, 131072, 1048576};
    std::vector<std::int32_t> widths{1, 4, 1024, 4096};
    std::vector<std::int32_t> lanes{1};
    bool select    = true;
    bool attention = true;
    int warmup     = 2;
    int repeat     = 0; // 0: as many replays as fit kAutoRepeatBudgetUs, within [3,50]
};

[[noreturn]] void usage(const char* message) {
    std::fprintf(stderr,
                 "error: %s\n"
                 "usage: ninfer_dsa_bench [--context L,...] [--width W,...] [--lanes B,...]"
                 " [--op select|attention|all] [--warmup N] [--repeat N]\n",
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
            options.select               = value == "select" || value == "all";
            options.attention            = value == "attention" || value == "all";
            if (!options.select && !options.attention) {
                usage("--op expects select, attention, or all");
            }
        } else if (argument == "--warmup") {
            options.warmup =
                bench::parse_number<int>(next("--warmup requires a value"), "--warmup");
        } else if (argument == "--repeat") {
            options.repeat =
                bench::parse_number<int>(next("--repeat requires a value"), "--repeat");
        } else {
            usage("unknown argument");
        }
    }
    for (const std::int32_t context : options.contexts) {
        if (context < kPageTokens || context > ops::kDsaMaximumCapacity ||
            context % kPageTokens != 0) {
            usage("--context values must be multiples of 64 in [64, 1048576]");
        }
    }
    for (const std::int32_t width : options.widths) {
        if (width < 1 || width > 65535) { usage("--width values must be in [1,65535]"); }
    }
    for (const std::int32_t lanes : options.lanes) {
        if (lanes < 1 || lanes > 12) { usage("--lanes values must be in [1,12]"); }
    }
    if (options.warmup < 0 || options.repeat < 0) { usage("--warmup/--repeat must be >= 0"); }
    return options;
}

// Deterministic uniform BF16 values (SplitMix64).
class Generator {
public:
    explicit Generator(std::uint64_t seed) : state_(seed) {}

    // A value uniform in [-scale, scale).
    std::uint16_t next_bf16(float scale = 1.0F) {
        const double unit = static_cast<double>(next() >> 11) * 0x1.0p-53;
        return bench::f32_to_bf16(scale * static_cast<float>(2.0 * unit - 1.0));
    }

    // An index uniform in [0, bound).
    std::size_t next_index(std::size_t bound) { return static_cast<std::size_t>(next() % bound); }

    std::vector<std::uint16_t> bf16(std::size_t count, float scale = 1.0F) {
        std::vector<std::uint16_t> values(count);
        for (auto& value : values) { value = next_bf16(scale); }
        return values;
    }

    // Bytes uniform in [low, high].
    std::vector<std::uint8_t> bytes(std::size_t count, std::uint8_t low, std::uint8_t high) {
        std::vector<std::uint8_t> values(count);
        for (auto& value : values) {
            value = static_cast<std::uint8_t>(low + next_index(std::size_t{high} - low + 1));
        }
        return values;
    }

private:
    std::uint64_t next() {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z               = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z               = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    std::uint64_t state_;
};

DeviceBuffer upload(const void* data, std::size_t bytes) {
    DeviceBuffer buffer(bytes);
    buffer.copy_from_host(data, bytes);
    return buffer;
}

template <typename T>
DeviceBuffer upload(const std::vector<T>& values) {
    return upload(values.data(), values.size() * sizeof(T));
}

// The paged state of `lanes` lanes of capacity C, its pages a shuffled permutation, filled
// through lane-batched dsa_state_append calls (row r appends lane r).
struct State {
    State(std::int32_t capacity_in, std::int32_t lanes_in, Generator& generator)
        : capacity(capacity_in), lanes(lanes_in), logical_pages(capacity_in / kPageTokens),
          pages(lanes_in * logical_pages),
          kv_codes(std::size_t{2} * kHeadDim * kPageTokens * static_cast<std::size_t>(pages)) {
        const auto page_bytes = [&](std::int32_t lead) {
            return DeviceBuffer(static_cast<std::size_t>(lead) * kPageTokens *
                                static_cast<std::size_t>(pages));
        };
        kv_scales    = page_bytes(2 * kKvGroups);
        index_codes  = page_bytes(kIndexDim);
        index_scales = page_bytes(1);
        // Fisher-Yates shuffle of the physical pages with the deterministic generator.
        const auto pages_c = static_cast<std::size_t>(pages);
        std::vector<std::int32_t> table(pages_c);
        for (std::size_t i = 0; i < pages_c; ++i) { table[i] = static_cast<std::int32_t>(i); }
        for (std::size_t i = pages_c - 1; i > 0; --i) {
            std::swap(table[i], table[generator.next_index(i + 1)]);
        }
        block_tables     = upload(table);
        const auto cells = [&](std::int32_t per_lane, std::size_t bytes) {
            return DeviceBuffer(static_cast<std::size_t>(per_lane) *
                                static_cast<std::size_t>(lanes) * bytes);
        };
        cached_codes  = cells(kCachedRows, std::size_t{2} * kHeadDim);
        cached_scales = cells(kCachedRows, std::size_t{2} * kKvGroups);
        cached_map    = cells(capacity, sizeof(std::uint16_t));
        cached_owners = cells(kCachedRows, sizeof(std::int32_t));
        cached_stamps = cells(kCachedRows, sizeof(std::int32_t));
        cached_clocks = cells(1, sizeof(std::int32_t));
        reset_cache(nullptr);

        // Checkpoint-like LayerNorm parameters; one chunk of K/V inputs is reused for every chunk,
        // while raw index keys differ per slot and lane.
        const DeviceBuffer norm_weight = upload(generator.bf16(kIndexDim, 1.0F));
        const DeviceBuffer norm_bias   = upload(generator.bf16(kIndexDim, 0.25F));
        const std::int32_t chunk       = std::min(capacity, kAppendChunk / lanes);
        const auto chunk_c             = static_cast<std::size_t>(chunk);
        const auto lanes_c             = static_cast<std::size_t>(lanes);
        const DeviceBuffer dkv         = upload(generator.bf16(lanes_c * chunk_c * 2 * kHeadDim));
        DeviceBuffer dkeys(lanes_c * chunk_c * kIndexDim * 2);
        DeviceBuffer dslots(lanes_c * chunk_c * sizeof(std::int32_t));
        std::vector<std::int32_t> host_lanes(lanes_c);
        for (std::size_t lane = 0; lane < lanes_c; ++lane) {
            host_lanes[lane] = static_cast<std::int32_t>(lane);
        }
        const DeviceBuffer dlanes = upload(host_lanes);
        std::vector<std::int32_t> host_slots(lanes_c * chunk_c);
        ops::DsaPagedState state = view();
        ops::DsaRowCache rows    = cache();
        for (std::int32_t begin = 0; begin < capacity; begin += chunk) {
            const std::int32_t width = std::min(chunk, capacity - begin);
            const auto width_c       = static_cast<std::size_t>(width);
            const auto keys          = generator.bf16(lanes_c * width_c * kIndexDim);
            dkeys.copy_from_host(keys.data(), keys.size() * 2);
            for (std::size_t lane = 0; lane < lanes_c; ++lane) {
                for (std::int32_t t = 0; t < width; ++t) {
                    host_slots[lane * width_c + static_cast<std::size_t>(t)] = begin + t;
                }
            }
            dslots.copy_from_host(host_slots.data(), lanes_c * width_c * sizeof(std::int32_t));
            const Tensor kv_t(dkv.p, DType::BF16, {2 * kHeadDim, width, lanes});
            const Tensor keys_t(dkeys.p, DType::BF16, {kIndexDim, width, lanes});
            const Tensor slots_t(dslots.p, DType::I32, {width, lanes});
            const Tensor lanes_t(dlanes.p, DType::I32, {lanes});
            const Tensor weight_t(norm_weight.p, DType::BF16, {kIndexDim});
            const Tensor bias_t(norm_bias.p, DType::BF16, {kIndexDim});
            ops::dsa_state_append(kv_t, keys_t, weight_t, bias_t, slots_t, lanes_t, state, rows,
                                  nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    [[nodiscard]] ops::DsaRowCache cache() const {
        return {
            .rows = {.codes = Tensor(cached_codes.p, DType::U8, {2 * kHeadDim, kCachedRows, lanes}),
                     .scales =
                         Tensor(cached_scales.p, DType::U8, {2 * kKvGroups, kCachedRows, lanes}),
                     .map = Tensor(cached_map.p, DType::U8, {2, capacity, lanes})},
            .owners = Tensor(cached_owners.p, DType::I32, {kCachedRows, lanes}),
            .stamps = Tensor(cached_stamps.p, DType::I32, {kCachedRows, lanes}),
            .clocks = Tensor(cached_clocks.p, DType::I32, {lanes})};
    }

    void reset_cache(cudaStream_t stream) const {
        ops::DsaRowCache rows = cache();
        for (std::int32_t lane = 0; lane < lanes; ++lane) {
            ops::dsa_row_cache_reset(rows, lane, stream);
        }
    }

    [[nodiscard]] ops::DsaPagedState view() const {
        const auto plane = [&](const DeviceBuffer& buffer, std::int32_t lead) {
            return Tensor(buffer.p, DType::U8, {lead, kPageTokens, pages});
        };
        return {Tensor(kv_codes.data(), DType::U8, {2 * kHeadDim, kPageTokens, pages}),
                plane(kv_scales, 2 * kKvGroups), plane(index_codes, kIndexDim),
                plane(index_scales, 1), Tensor(block_tables.p, DType::I32, {logical_pages, lanes})};
    }

    std::int32_t capacity;
    std::int32_t lanes;
    std::int32_t logical_pages;
    std::int32_t pages;
    PinnedHostBuffer kv_codes;
    DeviceBuffer kv_scales, index_codes, index_scales, block_tables;
    DeviceBuffer cached_codes, cached_scales, cached_map, cached_owners, cached_stamps,
        cached_clocks;
};

struct Measurement {
    bench::ColdTiming timing;
    double bytes = 0.0;
    double flops = 0.0;
};

// Graph capture needs a non-default stream.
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

int auto_repeat(const Options& options, const bench::TimedGraph& graph, DeviceBuffer& flush,
                cudaStream_t stream) {
    if (options.repeat > 0) { return options.repeat; }
    const bench::ColdTiming probe = bench::measure_cold_graph(graph, flush, stream, 0, 1);
    const auto fit                = static_cast<int>(kAutoRepeatBudgetUs / probe.median_us);
    return std::clamp(fit, kAutoRepeatMinimum, kAutoRepeatMaximum);
}

void print_row(const char* op, const State& state, std::int32_t width, const Measurement& m) {
    const double seconds = m.timing.median_us * 1.0e-6;
    const double gbs     = m.bytes / seconds / 1.0e9;
    std::printf("%-9s C=%7d B=%2d W=%5d  median=%10.2f us  min=%10.2f  p95=%10.2f  %7.1f GB/s "
                "(%5.1f%% roof)  %6.2f TFLOP/s\n",
                op, state.capacity, state.lanes, width, m.timing.median_us, m.timing.min_us,
                m.timing.p95_us, gbs, 100.0 * gbs / kDramRoofGBs, m.flops / seconds / 1.0e12);
}

void run_case(const Options& options, const State& state, std::int32_t width,
              const DeviceBuffer& head_weight, Generator& generator, DeviceBuffer& flush,
              cudaStream_t stream) {
    const std::int32_t context = state.capacity;
    const std::int32_t rows    = state.lanes;
    const std::int32_t queries = width * rows;
    const auto queries_c       = static_cast<std::size_t>(queries);

    std::vector<std::int32_t> host_slots(queries_c);
    std::vector<std::int32_t> host_lanes(static_cast<std::size_t>(rows));
    for (std::int32_t row = 0; row < rows; ++row) {
        host_lanes[static_cast<std::size_t>(row)] = row;
        for (std::int32_t t = 0; t < width; ++t) {
            host_slots[static_cast<std::size_t>(row) * width + static_cast<std::size_t>(t)] =
                context - width + t;
        }
    }
    const DeviceBuffer dslots = upload(host_slots);
    const DeviceBuffer dlanes = upload(host_lanes);
    const DeviceBuffer dindex = upload(generator.bf16(queries_c * kIndexHeads * kIndexDim));
    const DeviceBuffer dinput = upload(generator.bf16(queries_c * kInputDim));
    const DeviceBuffer dq     = upload(generator.bf16(queries_c * kQueryHeads * kHeadDim));
    DeviceBuffer dselected(static_cast<std::size_t>(kTopK) * queries_c * sizeof(std::int32_t));
    DeviceBuffer dcount(queries_c * sizeof(std::int32_t));
    DeviceBuffer dout(queries_c * kQueryHeads * kHeadDim * 2);

    const Tensor index_t(dindex.p, DType::BF16, {kIndexDim, kIndexHeads, width, rows});
    const Tensor input_t(dinput.p, DType::BF16, {kInputDim, width, rows});
    const Tensor weight_t(head_weight.p, DType::BF16, {kInputDim, kIndexHeads});
    const Tensor slots_t(dslots.p, DType::I32, {width, rows});
    const Tensor lanes_t(dlanes.p, DType::I32, {rows});
    Tensor selected_t(dselected.p, DType::I32, {kTopK, width, rows});
    Tensor count_t(dcount.p, DType::I32, {width, rows});
    const Tensor q_t(dq.p, DType::BF16, {kHeadDim, kQueryHeads, width, rows});
    Tensor out_t(dout.p, DType::BF16, {kHeadDim, kQueryHeads, width, rows});
    const ops::DsaPagedState view = state.view();
    ops::DsaRowCache cache        = state.cache();
    // Wider batches attend from a window holding the lane's rows by slot.
    const bool fetches = width <= kFetchWidth;
    DeviceBuffer window_codes, window_scales;
    ops::DsaRows attended = cache.rows;
    if (!fetches) {
        const auto context_c = static_cast<std::size_t>(context);
        window_codes         = upload(generator.bytes(context_c * 2 * kHeadDim, 0x00, 0x5F));
        window_scales        = upload(generator.bytes(context_c * 2 * kKvGroups, 110, 120));
        attended = {.codes  = Tensor(window_codes.p, DType::U8, {2 * kHeadDim, context}),
                    .scales = Tensor(window_scales.p, DType::U8, {2 * kKvGroups, context}),
                    .map    = Tensor()};
    }

    WorkspaceArena workspace(std::max<std::size_t>(
        {ops::dsa_index_select_workspace_bytes(queries, context),
         ops::dsa_selected_attention_workspace_bytes(queries, kTopK),
         fetches ? ops::dsa_row_fetch_workspace_bytes(kTopK, width, rows) : std::size_t{0},
         std::size_t{256}}));
    const auto select = [&](cudaStream_t target) {
        ops::dsa_index_select(index_t, input_t, weight_t, view, slots_t, lanes_t, context,
                              selected_t, count_t, workspace, target);
    };
    const auto attention = [&](cudaStream_t target) {
        ops::dsa_selected_attention(q_t, selected_t, count_t, lanes_t, attended, out_t, workspace,
                                    target);
    };
    const auto fetch = [&](cudaStream_t target) {
        ops::dsa_row_fetch(selected_t, count_t, lanes_t, view, cache, workspace, target);
    };
    select(stream);
    if (fetches) { fetch(stream); }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::int32_t> counts(queries_c);
    dcount.copy_to_host(counts.data(), queries_c * sizeof(std::int32_t));

    if (options.select) {
        bench::TimedGraph graph;
        graph.capture(stream, select);
        Measurement m;
        const int repeat = auto_repeat(options, graph, flush, stream);
        m.timing         = bench::measure_cold_graph(graph, flush, stream, options.warmup, repeat);
        // Index keys are read only when some query ranks: up to the longest prefix of every lane.
        std::int32_t ranked_tokens = 0;
        for (const std::int32_t slot : host_slots) {
            if (slot + 1 > kTopK) {
                ranked_tokens = std::max(ranked_tokens, slot + 1);
                m.flops += 2.0 * kIndexHeads * kIndexDim * static_cast<double>(slot + 1);
            }
        }
        m.bytes = static_cast<double>(rows) * static_cast<double>(ranked_tokens) * kIndexRowBytes +
                  (ranked_tokens > 0 ? kIndexHeads * kInputDim * 2.0 : 0.0) +
                  static_cast<double>(queries_c) *
                      (kIndexHeads * kIndexDim * 2.0 + kInputDim * 2.0 + 4.0 + kTopK * 4.0 + 4.0);
        print_row("select", state, width, m);
    }
    if (options.attention && fetches) {
        bench::TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t target) {
            state.reset_cache(target);
            fetch(target);
        });
        Measurement m;
        const int repeat = auto_repeat(options, graph, flush, stream);
        m.timing         = bench::measure_cold_graph(graph, flush, stream, options.warmup, repeat);
        std::vector<std::int32_t> ids(static_cast<std::size_t>(kTopK) * queries_c);
        dselected.copy_to_host(ids.data(), ids.size() * sizeof(std::int32_t));
        for (std::int32_t row = 0; row < rows; ++row) {
            std::set<std::int32_t> distinct;
            for (std::int32_t t = row * width; t < (row + 1) * width; ++t) {
                const auto first = ids.begin() + static_cast<std::ptrdiff_t>(t) * kTopK;
                distinct.insert(first, first + counts[static_cast<std::size_t>(t)]);
            }
            m.bytes += static_cast<double>(distinct.size()) * kKvRowBytes;
        }
        print_row("fetch", state, width, m);
    }
    if (options.attention) {
        bench::TimedGraph graph;
        graph.capture(stream, attention);
        Measurement m;
        const int repeat = auto_repeat(options, graph, flush, stream);
        m.timing         = bench::measure_cold_graph(graph, flush, stream, options.warmup, repeat);
        double listed    = 0.0;
        for (const std::int32_t count : counts) { listed += static_cast<double>(count); }
        m.bytes =
            listed * kKvRowBytes + static_cast<double>(queries_c) *
                                       (2.0 * kQueryHeads * kHeadDim * 2.0 + kTopK * 4.0 + 4.0);
        m.flops = listed * kQueryHeads * 4.0 * kHeadDim;
        print_row("attention", state, width, m);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        bench::print_device_caps("ninfer_dsa_bench");
        Generator generator(0x4453414265ULL);
        const DeviceBuffer head_weight =
            upload(generator.bf16(static_cast<std::size_t>(kIndexHeads) * kInputDim, 0.05F));
        DeviceBuffer flush(kFlushBytes);
        const Stream stream;
        for (const std::int32_t lanes : options.lanes) {
            for (const std::int32_t context : options.contexts) {
                const State state(context, lanes, generator);
                for (const std::int32_t width : options.widths) {
                    if (width > context || width * lanes > 65535) { continue; }
                    run_case(options, state, width, head_weight, generator, flush, stream.get());
                }
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_dsa_bench: %s\n", error.what());
        return 1;
    }
}
