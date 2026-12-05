// Streams every routed-expert record of the real Flash-Next artifact through
// ExpertRecordSource::stream (the parallel direct reader, in production slot geometry) and checks
// each record's SHA-256 against an independent oracle: a sequential Reader::read_bytes pass over
// each record tensor, whose records map to layer-major indices by their rank among the indices of
// that codec in the artifact's codec map. This covers the reader, the chunk-to-record mapping and
// the index assignment. No GPU is used; peak resident memory must stay far below the 50 GB
// streamed.
#include "artifact/reader.h"
#include "targets/qwen4/impl/load/expert_record_source.h"
#include "ninfer/ops/moe_expert_record.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fn  = ninfer::targets::qwen3_8_flash_next;
namespace ops = ninfer::ops;
using ninfer::artifact::Reader;
using Digest = std::array<unsigned char, 32>;

constexpr std::size_t kWindowBytes       = std::size_t{64} << 20;
constexpr std::uint64_t kMaxPeakRssBytes = std::uint64_t{1} << 30;

struct FreeDeleter {
    void operator()(std::byte* pointer) const noexcept { std::free(pointer); }
};

using Hash = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;

Hash new_hash() {
    Hash hash(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("cannot start SHA-256");
    }
    return hash;
}

void update(const Hash& hash, std::span<const std::byte> bytes) {
    if (EVP_DigestUpdate(hash.get(), bytes.data(), bytes.size()) != 1) {
        throw std::runtime_error("cannot update SHA-256");
    }
}

Digest finish(const Hash& hash) {
    Digest digest{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(hash.get(), digest.data(), &length) != 1 || length != digest.size()) {
        throw std::runtime_error("cannot finish SHA-256");
    }
    return digest;
}

std::uint64_t peak_rss_bytes() {
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);) {
        if (line.starts_with("VmHWM:")) { return std::stoull(line.substr(6)) * 1024; }
    }
    throw std::runtime_error("VmHWM is missing from /proc/self/status");
}

ninfer::artifact::FileRange file_range(const Reader& reader, const char* name) {
    const auto payload = reader.payload(name);
    return {payload.absolute_offset, payload.data.size()};
}

} // namespace

int main() {
    const char* path = std::getenv("NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS");
    if (path == nullptr || *path == '\0') {
        std::cout << "skip: set NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS\n";
        return 77;
    }
    try {
        const Reader reader(path);
        // The codec map, I32 [48, 512] little endian, read directly.
        const ninfer::artifact::FileRange map = file_range(reader, "text/routed_experts/codecs");
        std::vector<std::byte> map_bytes(static_cast<std::size_t>(map.bytes));
        (void)reader.read_bytes(map.offset, map_bytes);
        std::vector<ops::MoeExpertCodec> codecs(map_bytes.size() / 4);
        for (std::size_t i = 0; i < codecs.size(); ++i) {
            std::uint32_t value = 0;
            for (std::size_t b = 0; b < 4; ++b) {
                value |= std::to_integer<std::uint32_t>(map_bytes[i * 4 + b]) << (8 * b);
            }
            codecs[i] = static_cast<ops::MoeExpertCodec>(value);
        }
        const std::array<ninfer::artifact::FileRange, 2> tensors{
            file_range(reader, "text/routed_experts/e2m1_records"),
            file_range(reader, "text/routed_experts/f3_records")};
        const std::array<ops::MoeExpertCodec, 2> tensor_codecs{ops::MoeExpertCodec::Nvfp4G16,
                                                               ops::MoeExpertCodec::F3G32};

        // The parallel pass: one digest per record, written by the worker that delivered it.
        std::vector<std::unique_ptr<std::byte, FreeDeleter>> owners;
        std::vector<std::span<std::byte>> slots;
        for (std::size_t i = 0; i < Reader::stream_slot_count; ++i) {
            owners.emplace_back(static_cast<std::byte*>(
                std::aligned_alloc(Reader::direct_io_alignment, Reader::stream_slot_bytes)));
            if (!owners.back()) { throw std::bad_alloc(); }
            slots.emplace_back(owners.back().get(), Reader::stream_slot_bytes);
        }
        std::vector<Digest> streamed(codecs.size());
        std::vector<std::atomic<int>> deliveries(codecs.size());
        const fn::ExpertRecordSource source(path, codecs, tensors[0], tensors[1]);
        const auto begin = std::chrono::steady_clock::now();
        source.stream(
            [&](std::span<const fn::ExpertRecordView> chunk, std::size_t) {
                for (const fn::ExpertRecordView& record : chunk) {
                    const auto index = static_cast<std::size_t>(record.index);
                    const Hash hash  = new_hash();
                    update(hash, record.bytes);
                    streamed.at(index) = finish(hash);
                    deliveries.at(index).fetch_add(1);
                }
                return Reader::Completion{};
            },
            nullptr, slots);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();

        // The oracle: each tensor read sequentially; record r of a tensor is the r-th index
        // (ascending) whose codec map entry is that tensor's codec.
        std::vector<std::byte> window(kWindowBytes);
        std::size_t checked = 0;
        for (std::size_t t = 0; t < tensors.size(); ++t) {
            const auto record_bytes =
                static_cast<std::uint64_t>(ops::moe_expert_record_bytes(tensor_codecs[t]));
            std::vector<std::size_t> members;
            for (std::size_t i = 0; i < codecs.size(); ++i) {
                if (codecs[i] == tensor_codecs[t]) { members.push_back(i); }
            }
            if (members.size() * record_bytes != tensors[t].bytes) {
                throw std::runtime_error("record tensor size differs from the codec map");
            }
            Hash hash          = new_hash();
            std::size_t rank   = 0;
            std::uint64_t used = 0; // bytes of the current record hashed so far
            for (std::uint64_t done = 0; done < tensors[t].bytes;) {
                const auto bytes = static_cast<std::size_t>(
                    std::min<std::uint64_t>(window.size(), tensors[t].bytes - done));
                (void)reader.read_bytes(tensors[t].offset + done, std::span(window).first(bytes));
                for (std::size_t at = 0; at < bytes;) {
                    const auto take = static_cast<std::size_t>(
                        std::min<std::uint64_t>(record_bytes - used, bytes - at));
                    update(hash, std::span(window).subspan(at, take));
                    at += take;
                    used += take;
                    if (used == record_bytes) {
                        const std::size_t index = members.at(rank++);
                        if (finish(hash) != streamed[index] || deliveries[index].load() != 1) {
                            throw std::runtime_error("record " + std::to_string(index) +
                                                     " differs from the sequential read");
                        }
                        hash = new_hash();
                        used = 0;
                        ++checked;
                    }
                }
                done += bytes;
            }
        }
        if (checked != codecs.size()) { throw std::runtime_error("comparison was incomplete"); }
        const auto peak = peak_rss_bytes();
        std::cout << "streamed " << checked << " records ("
                  << static_cast<double>(tensors[0].bytes + tensors[1].bytes) / 1e9 << " GB) at "
                  << static_cast<double>(tensors[0].bytes + tensors[1].bytes) / seconds / 1e9
                  << " GB/s, every SHA-256 equal to the sequential read; peak RSS " << peak
                  << " bytes\n";
        if (peak > kMaxPeakRssBytes) { throw std::runtime_error("peak RSS grew with the stream"); }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
