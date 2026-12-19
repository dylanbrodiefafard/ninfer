// Mistral 5 Nano teacher-forced parity and greedy generation driver over the eager forward pass
// (src/targets/mistral5/impl/runtime/forward.h). See tools/parity/mistral5_nano/README.md.
//
// Teacher-forced mode runs S sequences of L tokens from a raw little-endian I32 file and writes
// their final normed hidden states, BF16 [S,L,3072] row-major, to OUT/hidden.bf16, which
// compare.py scores against the S1 panels. Generation mode prefills the whole token file as one
// prompt and decodes greedily, printing the generated ids.

#include "targets/mistral5/impl/runtime/expert_residency.h"
#include "targets/mistral5/impl/runtime/forward.h"
#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;
using Clock    = std::chrono::steady_clock;

constexpr std::string_view kUsage =
    " --artifact PATH --tokens FILE.i32 (--sequence-length L --out DIR | --generate N)\n"
    "   [--chunk N] [--reserve-gib G] [--host-gib G] [--route-counts FILE]\n"
    "  --sequence-length L  teacher-forced: the file holds S x L tokens; writes OUT/hidden.bf16\n"
    "  --generate N         greedy: prefill the whole file, then decode up to N tokens\n"
    "  --chunk N            tokens per forward call (default 1024)\n"
    "  --reserve-gib G      device memory left beside the VRAM expert slots (default 3)\n"
    "  --host-gib G         pinned host expert pool (default: every record not in VRAM)\n"
    "  --route-counts FILE  write the decode lookups per record, U64 [28,512], at exit\n";

constexpr std::int32_t kEos = 2; // tekken </s>

struct Options {
    std::filesystem::path artifact;
    std::filesystem::path tokens;
    std::filesystem::path out;
    std::int32_t sequence_length = 0;
    std::int32_t generate        = 0;
    std::int32_t chunk           = 1024;
    std::filesystem::path route_counts;
    std::optional<double> host_gib;
    double reserve_gib = 3.0;
};

std::int32_t parse_int(std::string_view text, std::string_view flag) {
    std::size_t used = 0;
    const int value  = std::stoi(std::string(text), &used);
    if (used != text.size() || value < 0) {
        throw std::invalid_argument(std::string(flag) + " needs a non-negative integer");
    }
    return value;
}

Options parse(std::span<char*> args) {
    Options options;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view flag = args[i];
        if (i + 1 >= args.size()) {
            throw std::invalid_argument(std::string(flag) + " needs a value");
        }
        const std::string_view value = args[++i];
        if (flag == "--artifact") {
            options.artifact = value;
        } else if (flag == "--tokens") {
            options.tokens = value;
        } else if (flag == "--out") {
            options.out = value;
        } else if (flag == "--sequence-length") {
            options.sequence_length = parse_int(value, flag);
        } else if (flag == "--generate") {
            options.generate = parse_int(value, flag);
        } else if (flag == "--chunk") {
            options.chunk = parse_int(value, flag);
        } else if (flag == "--host-gib") {
            options.host_gib = std::stod(std::string(value));
        } else if (flag == "--route-counts") {
            options.route_counts = value;
        } else if (flag == "--reserve-gib") {
            options.reserve_gib = std::stod(std::string(value));
        } else {
            throw std::invalid_argument("unknown option " + std::string(flag));
        }
    }
    const bool teacher = options.sequence_length > 0;
    if (options.artifact.empty() || options.tokens.empty() || teacher == (options.generate > 0) ||
        (teacher && options.out.empty()) || options.chunk < 1) {
        throw std::invalid_argument("invalid options");
    }
    return options;
}

std::vector<std::int32_t> read_tokens(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    const auto bytes = static_cast<std::size_t>(file.tellg());
    if (bytes == 0 || bytes % sizeof(std::int32_t) != 0) {
        throw std::runtime_error(path.string() + " is not a nonempty I32 array");
    }
    std::vector<std::int32_t> tokens(bytes / sizeof(std::int32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(bytes));
    if (!file) { throw std::runtime_error("short read of " + path.string()); }
    return tokens;
}

// VRAM expert slots that leave `reserve_gib` of device memory free.
std::int32_t automatic_vram_slots(double reserve_gib) {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const auto reserve = static_cast<std::size_t>(reserve_gib * double(std::size_t{1} << 30));
    if (free_bytes <= reserve) { throw std::runtime_error("no device memory for expert slots"); }
    return static_cast<std::int32_t>(std::min<std::int64_t>(
        static_cast<std::int64_t>((free_bytes - reserve) / nano::ExpertResidency::kRecordBytes),
        nano::ExpertResidency::kRecords));
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Runs `tokens` through the forward pass in calls of at most `chunk` tokens; calls `each` with
// every call's hidden states BF16 [H,T] after the call's work completes.
template <class Each>
void run_chunked(nano::Forward& forward, std::span<const std::int32_t> tokens, std::int32_t chunk,
                 cudaStream_t stream, Each&& each) {
    for (std::size_t begin = 0; begin < tokens.size(); begin += static_cast<std::size_t>(chunk)) {
        const std::size_t count = std::min(tokens.size() - begin, static_cast<std::size_t>(chunk));
        const ninfer::Tensor hidden = forward.run(tokens.subspan(begin, count), stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        each(hidden);
    }
}

void report_reads(const nano::ExpertResidency& experts) {
    const nano::ExpertResidencyStats& s = experts.stats();
    std::printf("experts: %llu VRAM hits, %llu promoted, %llu mapped, %llu file reads (%.2f s)\n",
                static_cast<unsigned long long>(s.vram_hits),
                static_cast<unsigned long long>(s.promotions),
                static_cast<unsigned long long>(s.mapped_reads),
                static_cast<unsigned long long>(s.file_reads), s.file_seconds);
}

void teacher_forced(const Options& options, nano::Forward& forward,
                    const nano::ExpertResidency& experts, std::span<const std::int32_t> tokens,
                    cudaStream_t stream) {
    const auto length = static_cast<std::size_t>(options.sequence_length);
    if (tokens.size() % length != 0) {
        throw std::invalid_argument("the token count is not a multiple of --sequence-length");
    }
    std::filesystem::create_directories(options.out);
    std::ofstream out(options.out / "hidden.bf16", std::ios::binary);
    std::vector<std::uint16_t> host;
    for (std::size_t s = 0; s < tokens.size() / length; ++s) {
        forward.reset(stream);
        const auto start = Clock::now();
        run_chunked(forward, tokens.subspan(s * length, length), options.chunk, stream,
                    [&](const ninfer::Tensor& hidden) {
                        host.resize(static_cast<std::size_t>(hidden.numel()));
                        CUDA_CHECK(cudaMemcpy(host.data(), hidden.data, hidden.bytes(),
                                              cudaMemcpyDeviceToHost));
                        out.write(reinterpret_cast<const char*>(host.data()),
                                  static_cast<std::streamsize>(hidden.bytes()));
                    });
        std::printf("sequence %zu: %zu tokens in %.2f s\n", s, length, seconds_since(start));
        report_reads(experts);
    }
    if (!out) {
        throw std::runtime_error("cannot write " + (options.out / "hidden.bf16").string());
    }
}

void generate(const Options& options, nano::Forward& forward, const nano::ExpertResidency& experts,
              std::span<const std::int32_t> prompt, cudaStream_t stream) {
    const std::int32_t vocab = nano::Geometry::vocab_rows;
    ninfer::DeviceBuffer logits_buffer(sizeof(float) * static_cast<std::size_t>(vocab));
    ninfer::Tensor logits(logits_buffer.p, ninfer::DType::FP32, {vocab, 1});
    std::vector<float> host(static_cast<std::size_t>(vocab));
    ninfer::Tensor last;
    const auto greedy = [&] {
        forward.logits(last, logits, stream);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), logits.data, logits.bytes(), cudaMemcpyDeviceToHost,
                                   stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return static_cast<std::int32_t>(std::max_element(host.begin(), host.end()) - host.begin());
    };
    forward.reset(stream);
    const auto prefill_start = Clock::now();
    run_chunked(forward, prompt, options.chunk, stream,
                [&](const ninfer::Tensor& hidden) { last = hidden.slice(1, hidden.ne[1] - 1, 1); });
    std::int32_t next = greedy();
    std::printf("prefill: %zu tokens in %.2f s\n", prompt.size(), seconds_since(prefill_start));
    report_reads(experts);
    std::vector<std::int32_t> generated{next};
    const auto decode_start = Clock::now();
    while (static_cast<std::int32_t>(generated.size()) < options.generate && next != kEos) {
        last = forward.run(std::span<const std::int32_t>(&next, 1), stream);
        next = greedy();
        generated.push_back(next);
    }
    const double decode_seconds = seconds_since(decode_start);
    std::printf("decode: %zu tokens in %.2f s (%.2f tok/s)\n", generated.size() - 1, decode_seconds,
                decode_seconds > 0.0 ? double(generated.size() - 1) / decode_seconds : 0.0);
    report_reads(experts);
    std::printf("generated:");
    for (const std::int32_t id : generated) { std::printf(" %d", id); }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::span<char*> args(argv + 1, static_cast<std::size_t>(argc - 1));
        if (args.empty()) {
            std::cout << "usage: " << argv[0] << kUsage;
            return 2;
        }
        const Options options                  = parse(args);
        const std::vector<std::int32_t> tokens = read_tokens(options.tokens);
        ninfer::DeviceContext device(0);
        const ninfer::artifact::Reader reader(options.artifact);
        auto start = Clock::now();
        const nano::LoadedModel model(reader, device);
        std::printf("dense load: %.2f s\n", seconds_since(start));

        const std::int32_t vram_slots = automatic_vram_slots(options.reserve_gib);
        const std::int64_t remainder =
            nano::ExpertResidency::kRecords - (vram_slots - nano::ExpertResidency::kSpareSlots);
        const auto host_slots = static_cast<std::int32_t>(
            options.host_gib
                ? static_cast<std::int64_t>(*options.host_gib * double(std::size_t{1} << 30) /
                                            double(nano::ExpertResidency::kRecordBytes))
                : remainder);
        start = Clock::now();
        nano::ExpertResidency experts(model.expert_records(), vram_slots, host_slots, {},
                                      device.copy_stream);
        std::printf("expert residency: %d VRAM and %d host slots (%lld records in neither) in "
                    "%.2f s\n",
                    experts.vram_slots(), experts.host_slots(),
                    static_cast<long long>(std::max<std::int64_t>(0, remainder - host_slots)),
                    seconds_since(start));

        const auto context = static_cast<std::int32_t>(
            options.sequence_length > 0
                ? options.sequence_length
                : static_cast<std::int32_t>(tokens.size()) + options.generate);
        nano::Forward forward(model.view(), experts, std::min(options.chunk, context), context);
        if (options.sequence_length > 0) {
            teacher_forced(options, forward, experts, tokens, device.stream);
        } else {
            generate(options, forward, experts, tokens, device.stream);
        }
        if (!options.route_counts.empty()) {
            const std::span<const std::uint64_t> counts = experts.lookup_counts();
            std::ofstream out(options.route_counts, std::ios::binary);
            out.write(reinterpret_cast<const char*>(counts.data()),
                      static_cast<std::streamsize>(counts.size_bytes()));
            if (!out) { throw std::runtime_error("cannot write " + options.route_counts.string()); }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
