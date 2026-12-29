// Mistral 5 Nano teacher-forced parity and greedy generation driver over the family Program
// (src/targets/mistral5/impl/runtime/program.h). See tools/parity/mistral5_nano/README.md.
//
// Teacher-forced mode runs S sequences of L tokens from a raw little-endian I32 file, each on a
// fresh Program lane, and writes their final normed hidden states, BF16 [S,L,3072] row-major, to
// OUT/hidden.bf16, which compare.py scores against the S1 panels. Generation mode prefills the
// whole token file as one prompt on each of N lanes and decodes them greedily in shared rounds,
// printing lane 0's generated ids and every lane whose ids differ from them.

#include "targets/mistral5/impl/runtime/program.h"

#include NINFER_MISTRAL5_LEAF_MODEL

#include "artifact/reader.h"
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
    "   [--chunk N] [--lanes N] [--headroom-gib G] [--host-gib G] [--route-counts FILE]\n"
    "  --sequence-length L  teacher-forced: the file holds S x L tokens; writes OUT/hidden.bf16\n"
    "  --generate N         greedy: prefill the whole file, then decode up to N tokens\n"
    "  --chunk N            tokens per prefill step (default 4096)\n"
    "  --lanes N            generation: run the prompt on N lanes in shared decode rounds\n"
    "  --headroom-gib G     device memory left free beside the VRAM expert slots (default 0)\n"
    "  --host-gib G         pinned host expert pool (default: every record not in VRAM)\n"
    "  --route-counts FILE  write the decode lookups per record, U64 [29,512] (the trunk, then "
    "the\n"
    "                       MTP head), at exit\n";

constexpr std::int32_t kEos = 2; // tekken </s>

struct Options {
    std::filesystem::path artifact;
    std::filesystem::path tokens;
    std::filesystem::path out;
    std::int32_t sequence_length = 0;
    std::int32_t generate        = 0;
    std::int32_t chunk           = 4096;
    std::int32_t lanes           = 1;
    std::filesystem::path route_counts;
    std::optional<double> host_gib;
    double headroom_gib = 0.0;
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
        } else if (flag == "--lanes") {
            options.lanes = parse_int(value, flag);
        } else if (flag == "--host-gib") {
            options.host_gib = std::stod(std::string(value));
        } else if (flag == "--route-counts") {
            options.route_counts = value;
        } else if (flag == "--headroom-gib") {
            options.headroom_gib = std::stod(std::string(value));
        } else {
            throw std::invalid_argument("unknown option " + std::string(flag));
        }
    }
    const bool teacher = options.sequence_length > 0;
    if (options.artifact.empty() || options.tokens.empty() || teacher == (options.generate > 0) ||
        (teacher && (options.out.empty() || options.lanes != 1)) || options.chunk < 1 ||
        options.lanes < 1 || options.headroom_gib < 0.0) {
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

std::size_t gib_bytes(double gib) {
    return static_cast<std::size_t>(gib * static_cast<double>(std::size_t{1} << 30));
}

double gib(std::size_t bytes) {
    return static_cast<double>(bytes) / static_cast<double>(std::size_t{1} << 30);
}

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void report_lookups(const char* traffic, const nano::ExpertLookupStats& lookups) {
    std::printf("experts %s: %llu VRAM hits, %llu copy-slot hits, %llu promoted, %llu mapped\n",
                traffic, static_cast<unsigned long long>(lookups.vram_hits),
                static_cast<unsigned long long>(lookups.copy_hits),
                static_cast<unsigned long long>(lookups.promotions),
                static_cast<unsigned long long>(lookups.mapped_reads));
}

void report_reads(const nano::ExpertResidency& experts) {
    const nano::ExpertResidencyStats& s = experts.stats();
    report_lookups("prefill", s.prefill);
    report_lookups("decode", s.decode);
    std::printf("experts: %llu decode evictions, %llu file reads (%.2f s)\n",
                static_cast<unsigned long long>(s.decode_evictions),
                static_cast<unsigned long long>(s.file_reads), s.file_seconds);
}

void teacher_forced(const Options& options, nano::Program& program,
                    std::span<const std::int32_t> tokens, cudaStream_t stream) {
    const auto length = static_cast<std::size_t>(options.sequence_length);
    if (tokens.size() % length != 0) {
        throw std::invalid_argument("the token count is not a multiple of --sequence-length");
    }
    std::filesystem::create_directories(options.out);
    std::ofstream out(options.out / "hidden.bf16", std::ios::binary);
    std::vector<std::uint16_t> host;
    const auto chunk = static_cast<std::size_t>(program.prefill_chunk_tokens());
    for (std::size_t s = 0; s < tokens.size() / length; ++s) {
        const std::optional<nano::Lane> lane =
            program.open_lane(static_cast<std::int64_t>(length), nano::LaneSampling{});
        if (!lane.has_value()) { throw std::runtime_error("no lane for the sequence"); }
        const auto start                             = Clock::now();
        const std::span<const std::int32_t> sequence = tokens.subspan(s * length, length);
        for (std::size_t begin = 0; begin < length; begin += chunk) {
            const std::size_t count = std::min(length - begin, chunk);
            const ninfer::Tensor hidden =
                program.prefill_forward().prefill(*lane, sequence.subspan(begin, count),
                                                  program.expert_store(), nano::ChunkTail::Skip);
            host.resize(static_cast<std::size_t>(hidden.numel()));
            CUDA_CHECK(cudaMemcpyAsync(host.data(), hidden.data, hidden.bytes(),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            out.write(reinterpret_cast<const char*>(host.data()),
                      static_cast<std::streamsize>(hidden.bytes()));
        }
        program.close_lane(*lane);
        std::printf("sequence %zu: %zu tokens in %.2f s\n", s, length, seconds_since(start));
        report_reads(program.experts());
    }
    if (!out) {
        throw std::runtime_error("cannot write " + (options.out / "hidden.bf16").string());
    }
}

void generate(const Options& options, nano::Program& program,
              std::span<const std::int32_t> prompt) {
    const auto reserve = static_cast<std::int64_t>(prompt.size()) + options.generate;
    std::vector<nano::Lane> lanes;
    std::vector<std::vector<std::int32_t>> generated(static_cast<std::size_t>(options.lanes));
    const auto prefill_start = Clock::now();
    for (std::vector<std::int32_t>& ids : generated) {
        const std::optional<nano::Lane> lane = program.open_lane(reserve, nano::LaneSampling{});
        if (!lane.has_value()) { throw std::runtime_error("no lane or pages for the prompt"); }
        lanes.push_back(*lane);
        std::span<const std::int32_t> remaining = prompt;
        for (;;) {
            const nano::PrefillStep step = program.prefill_step(*lane, remaining);
            remaining = remaining.subspan(static_cast<std::size_t>(step.consumed));
            if (step.complete) {
                ids.push_back(step.next_token);
                break;
            }
        }
    }
    std::printf("prefill: %d x %zu tokens in %.2f s\n", options.lanes, prompt.size(),
                seconds_since(prefill_start));
    report_reads(program.experts());

    // Every lane decodes until it stops; a stopped lane leaves the rounds.
    const auto decode_start = Clock::now();
    std::size_t decoded     = 0;
    for (;;) {
        std::vector<nano::Lane> round;
        std::vector<std::int32_t> anchors;
        std::vector<std::size_t> owners;
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const std::vector<std::int32_t>& ids = generated[i];
            if (static_cast<std::int32_t>(ids.size()) < options.generate && ids.back() != kEos) {
                round.push_back(lanes[i]);
                anchors.push_back(ids.back());
                owners.push_back(i);
            }
        }
        if (round.empty()) { break; }
        const std::vector<std::uint32_t> limits(round.size(), 1);
        const nano::RoundRows rows =
            program.decode_round(round, anchors, limits, nano::RoundLogprobs::Skip);
        for (std::size_t r = 0; r < round.size(); ++r) {
            generated[owners[r]].push_back(rows.tokens[r]);
        }
        program.resolve_round(rows.counts);
        decoded += round.size();
    }
    const double decode_seconds = seconds_since(decode_start);
    std::printf("decode: %zu tokens in %.2f s (%.2f tok/s)\n", decoded, decode_seconds,
                decode_seconds > 0.0 ? static_cast<double>(decoded) / decode_seconds : 0.0);
    report_reads(program.experts());
    std::printf("generated:");
    for (const std::int32_t id : generated[0]) { std::printf(" %d", id); }
    std::printf("\n");
    for (std::size_t i = 1; i < generated.size(); ++i) {
        if (generated[i] == generated[0]) { continue; }
        const auto diverged = std::ranges::mismatch(generated[i], generated[0]).in1;
        std::printf("lane %zu differs from token %td:", i, diverged - generated[i].begin());
        for (const std::int32_t id : generated[i]) { std::printf(" %d", id); }
        std::printf("\n");
    }
    for (const nano::Lane lane : lanes) { program.close_lane(lane); }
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

        const bool teacher = options.sequence_length > 0;
        nano::ProgramOptions program_options;
        program_options.lanes = options.lanes;
        program_options.context_tokens =
            teacher ? options.sequence_length
                    : static_cast<std::int32_t>(tokens.size()) + options.generate;
        program_options.prefill_chunk_tokens =
            std::min(options.chunk, program_options.context_tokens);
        program_options.kv_capacity_headroom_bytes = gib_bytes(options.headroom_gib);
        if (options.host_gib) { program_options.expert_host_bytes = gib_bytes(*options.host_gib); }
        start = Clock::now();
        nano::Program program(model, program_options, device);
        const nano::ProgramMemory memory = program.memory();
        std::printf("program: %d VRAM and %d host expert slots, %.2f GiB lane state, %.2f GiB "
                    "activations and workspace, in %.2f s\n",
                    program.experts().vram_slots(), program.experts().host_slots(),
                    gib(memory.state_bytes), gib(memory.activation_bytes + memory.workspace_bytes),
                    seconds_since(start));

        if (teacher) {
            teacher_forced(options, program, tokens, device.stream);
        } else {
            generate(options, program, tokens);
        }
        if (!options.route_counts.empty()) {
            const std::span<const std::uint64_t> counts = program.experts().lookup_counts();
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
