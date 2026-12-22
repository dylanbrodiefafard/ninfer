// The Engram row feeder on a CUDA device, with a synthetic sparse table whose records are a
// function of their row id: every byte that a prefill sub-chunk or a decode round uploads equals
// the record of the row the hash names, whether the rows were read ahead or not, and across the
// alternation of the two host slots. A failed read surfaces at the sub-chunk that needed the rows,
// and a drain discards rows read ahead. TMPDIR must allow O_DIRECT and sparse files.

#include "../../artifact_fixture.h"
#include "core/arena.h"
#include "core/cuda_event.h"
#include "core/device.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace ds = ninfer::targets::deepseek_v4_1_flash;

using Tokens = std::vector<std::int32_t>;
using Bytes  = std::vector<std::uint8_t>;
using Rows   = std::array<ninfer::Tensor, ds::kEngramLayers>;

constexpr std::string_view kBinding =
    "tensor-sha256-v1:83cf600a6b99aad01c3b3f48cfc189b4d16f9f38138fed7ca8c26f955e6e1cad";
constexpr std::int64_t kRows        = 768'022'850;
constexpr std::int64_t kPages       = 27'429'388;
constexpr std::int64_t kPageBytes   = 4096;
constexpr std::int64_t kRowsPerPage = 28;
constexpr std::size_t kRowBytes     = ninfer::ops::kEngramRowBytes;
constexpr std::int32_t kMaxTokens   = 64;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

ds::EngramHash make_hash() {
    std::vector<std::int32_t> token_map(129'280);
    for (std::size_t i = 0; i < token_map.size(); ++i) {
        token_map[i] = static_cast<std::int32_t>(i * 7919 % ds::kEngramCompressedTokens);
    }
    constexpr std::array<std::array<std::int64_t, ds::kEngramMaxNgram>, ds::kEngramLayers>
        multipliers{{{40'503'107, 7'368'787, 86'028'121, 15'485'863},
                     {32'452'843, 49'979'687, 67'867'967, 982'451'653}}};
    constexpr std::int64_t kHeads = std::int64_t{ds::kEngramLayers} * ds::kEngramColumns;
    ds::EngramHash::Table sizes{};
    ds::EngramHash::Table offsets{};
    std::int64_t head = 0;
    for (std::size_t e = 0; e < sizes.size(); ++e) {
        for (std::size_t c = 0; c < sizes[e].size(); ++c, ++head) {
            sizes[e][c]   = kRows / kHeads - static_cast<std::int64_t>(c);
            offsets[e][c] = head * (kRows / kHeads);
        }
    }
    return {std::move(token_map), multipliers, sizes, offsets};
}

// Eighteen little-endian words, distinct between rows and within a row.
std::array<std::uint64_t, kRowBytes / sizeof(std::uint64_t)> record(std::int64_t row) {
    std::array<std::uint64_t, kRowBytes / sizeof(std::uint64_t)> words{};
    for (std::size_t i = 0; i < words.size(); ++i) {
        words[i] = (static_cast<std::uint64_t>(row) + 1) * 0x9E3779B97F4A7C15ULL + i;
    }
    return words;
}

// [2][T][24] row ids of `tokens` after `history`.
std::vector<std::int64_t> row_ids(const ds::EngramHash& hash, const Tokens& history,
                                  const Tokens& tokens) {
    const std::size_t count = tokens.size() * ds::kEngramColumns;
    std::vector<std::int64_t> rows(ds::kEngramLayers * count);
    const std::span all(rows);
    hash.rows(history, tokens, {all.first(count), all.subspan(count)});
    return rows;
}

void write_header(const std::filesystem::path& path) {
    const nlohmann::json header{
        {"format", "deepseek-v4.1-engram-iq4nl"},
        {"version", 1},
        {"row_codec", "IQ4_NL"},
        {"rows", kRows},
        {"row_bytes", kRowBytes},
        {"page_bytes", kPageBytes},
        {"rows_per_page", kRowsPerPage},
        {"pages_offset", kPageBytes},
        {"artifact_binding", kBinding},
        {"pages", kPages},
        {"source", {{"sha256", ds::engram_source_sha256(ds::Checkpoint::V1214)}}},
        {"hot",
         {{"offset", (kPages + 1) * kPageBytes},
          {"pages", 0},
          {"rows", 0},
          {"rows_per_page", 27},
          {"row_offset", 112}}},
    };
    const std::string text = header.dump();
    std::ofstream(path, std::ios::binary) << text;
    std::filesystem::resize_file(path, static_cast<std::uintmax_t>((kPages + 1) * kPageBytes));
}

void write_records(const std::filesystem::path& path, const std::vector<std::int64_t>& rows) {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    for (const std::int64_t row : rows) {
        const auto words = record(row);
        file.seekp((row / kRowsPerPage + 1) * kPageBytes +
                   row % kRowsPerPage * static_cast<std::int64_t>(kRowBytes));
        file.write(reinterpret_cast<const char*>(words.data()), kRowBytes);
    }
    file.close();
    require(static_cast<bool>(file), "cannot write the table's records");
}

// Waits on `compute` for each module, copies it back and compares it with the named rows.
void check_upload(const ds::EngramFeeder::Ready& ready, const Rows& device,
                  const std::vector<std::int64_t>& rows, cudaStream_t compute,
                  const std::string& name) {
    const std::size_t count = rows.size() / ds::kEngramLayers;
    for (std::size_t module = 0; module < ready.size(); ++module) {
        Bytes got(count * kRowBytes);
        CUDA_CHECK(cudaStreamWaitEvent(compute, ready[module], 0));
        CUDA_CHECK(cudaMemcpyAsync(got.data(), device[module].data, got.size(),
                                   cudaMemcpyDeviceToHost, compute));
        CUDA_CHECK(cudaStreamSynchronize(compute));
        for (std::size_t i = 0; i < count; ++i) {
            const auto want  = record(rows[module * count + i]);
            const auto* data = reinterpret_cast<const std::uint8_t*>(want.data());
            require(std::equal(data, data + kRowBytes, got.data() + i * kRowBytes),
                    name + ": module " + std::to_string(module) + " row " + std::to_string(i) +
                        " differs");
        }
    }
}

template <class Error>
void require_error(const auto& call, const std::string& name) {
    try {
        call();
    } catch (const Error&) { return; }
    throw std::runtime_error(name + " was accepted");
}

void run(cudaStream_t compute) {
    const ds::EngramHash hash = make_hash();
    const ninfer::test::artifact_fixture::TemporaryArtifact tier{
        std::filesystem::temp_directory_path() / "ninfer_deepseek_engram_feeder.bin"};
    write_header(tier.path);

    // One prompt in sub-chunks of several lengths, each hashed after the last tokens before it.
    constexpr std::array<std::size_t, 7> kLengths{64, 64, 64, 10, 64, 64, 64};
    std::vector<Tokens> chunks;
    std::vector<Tokens> histories;
    std::vector<std::vector<std::int64_t>> rows;
    std::int32_t token = 11;
    for (const std::size_t length : kLengths) {
        Tokens tokens(length);
        for (std::int32_t& id : tokens) { id = token = (token * 73 + 1009) % 129'280; }
        histories.push_back(chunks.empty() ? Tokens{}
                                           : Tokens(chunks.back().end() - 3, chunks.back().end()));
        rows.push_back(row_ids(hash, histories.back(), tokens));
        write_records(tier.path, rows.back());
        chunks.push_back(std::move(tokens));
    }

    ds::EngramFeeder feeder(tier.path, std::string(kBinding), ds::Checkpoint::V1214, hash, 0,
                            kMaxTokens);
    ninfer::DeviceArena arena(std::size_t{4} * kMaxTokens * ds::kEngramColumnBytes);
    Rows device;
    for (ninfer::Tensor& module : device) {
        module = arena.alloc(ninfer::DType::U8, {ds::kEngramColumnBytes, kMaxTokens});
    }
    const auto segment = [&](std::size_t i) {
        return ds::EngramFeeder::Segment{histories[i], chunks[i]};
    };
    const auto prefill = [&](std::size_t i, bool ahead) {
        const auto ready = feeder.enqueue_prefill(segment(i), device, compute);
        // As in the Program, the whole sub-chunk is the next one's history.
        if (ahead) { feeder.read_ahead({chunks[i], chunks[i + 1]}); }
        check_upload(ready, device, rows[i], compute, "sub-chunk " + std::to_string(i));
        require(feeder.settle_prefill().count() > 0, "a sub-chunk's host time is missing");
    };
    const auto decode = [&](std::size_t i) {
        const auto one = segment(i);
        feeder.prepare(std::span(&one, 1), static_cast<std::int32_t>(one.tokens.size()));
        const auto ready =
            feeder.enqueue(device, static_cast<std::int32_t>(one.tokens.size()), compute);
        check_upload(ready, device, rows[i], compute, "decode round " + std::to_string(i));
        feeder.check_failure();
    };

    // A step of three sub-chunks, a decode round on the slot the graphs hold, and a step of two.
    prefill(0, true);
    prefill(1, true);
    prefill(2, false);
    decode(0);
    prefill(3, true);
    prefill(4, false);
    decode(3);

    // Rows read ahead belong to the next sub-chunk alone, and a drain discards them.
    feeder.read_ahead(segment(1));
    require_error<std::logic_error>([&] { feeder.read_ahead(segment(2)); }, "a second read-ahead");
    require_error<std::logic_error>([&] { decode(0); }, "a decode round during a read-ahead");
    require_error<std::logic_error>(
        [&] { static_cast<void>(feeder.enqueue_prefill(segment(2), device, compute)); },
        "another segment's rows");
    feeder.drain(compute);
    decode(1);
    prefill(2, false);

    // A failed read belongs to the sub-chunk whose rows it lost, not to the one before it. The
    // last two sub-chunks' rows have not been read, so no cache holds them.
    const auto ready = feeder.enqueue_prefill(segment(4), device, compute);
    std::filesystem::resize_file(tier.path, static_cast<std::uintmax_t>(kPageBytes));
    feeder.read_ahead(segment(5));
    check_upload(ready, device, rows[4], compute, "the sub-chunk before a failed read");
    static_cast<void>(feeder.settle_prefill());
    static_cast<void>(feeder.enqueue_prefill(segment(5), device, compute));
    feeder.drain(compute);
    require_error<std::runtime_error>([&] { static_cast<void>(feeder.settle_prefill()); },
                                      "a failed read ahead");
    static_cast<void>(feeder.enqueue_prefill(segment(6), device, compute));
    feeder.drain(compute);
    require_error<std::runtime_error>([&] { static_cast<void>(feeder.settle_prefill()); },
                                      "a failed read");
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cerr << "no CUDA device; skipping\n";
            return 77;
        }
        ninfer::CudaStream compute;
        run(compute.get());
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
