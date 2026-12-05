// ExpertRecordSource::stream on a synthetic artifact (no GPU): records of both codecs are written
// into two raw payload objects of a temporary .ninfer file and streamed by three workers through
// slots smaller than the tensors, so a record is delivered with the right layer-major index, codec
// and bytes, each exactly once, in ascending order within a chunk, with its slot borrowed until the
// sink's completion ran and the progress callback ending at the total. A throwing sink ends the
// pass with its exception after the other chunks settled, and a codec map that disagrees with the
// tensor sizes is rejected.

#include "artifact_fixture.h"
#include "artifact/reader.h"
#include "targets/qwen4/impl/load/expert_record_source.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fn  = ninfer::targets::qwen3_8_flash_next;
namespace ops = ninfer::ops;
using ninfer::artifact::Reader;
using ops::MoeExpertCodec;
using Json = nlohmann::json;

namespace {

constexpr std::size_t kNvfp4Bytes  = 2'764'800;
constexpr std::size_t kF3Bytes     = 1'996'800;
constexpr std::size_t kBufferBytes = std::size_t{8} << 20;

int failures = 0;

void expect(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

std::byte pattern(std::size_t index, std::size_t offset) {
    return static_cast<std::byte>((index * 131U + offset * 7U + (offset >> 9)) & 0xffU);
}

struct FreeDeleter {
    void operator()(std::byte* pointer) const noexcept { std::free(pointer); }
};

} // namespace

int main() {
    try {
        // Sixteen records: the NVFP4 ones scattered, so a tensor's order differs from the index
        // order of the codec map.
        std::vector<MoeExpertCodec> codecs(16, MoeExpertCodec::F3G32);
        for (const std::size_t e : {0, 3, 4, 9, 10, 15, 12}) {
            codecs[e] = MoeExpertCodec::Nvfp4G16;
        }
        std::array<std::vector<std::size_t>, 2> members;
        for (std::size_t i = 0; i < codecs.size(); ++i) {
            members[static_cast<std::size_t>(codecs[i])].push_back(i);
        }
        const std::size_t nvfp4_bytes = members[0].size() * kNvfp4Bytes;
        const std::size_t f3_offset   = (nvfp4_bytes + 255) / 256 * 256;
        const std::size_t f3_bytes    = members[1].size() * kF3Bytes;
        const Json directory{
            {"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
            {"objects", Json::array({{{"name", "nvfp4"},
                                      {"kind", "resource"},
                                      {"encoding", "raw-bytes-v1"},
                                      {"offset", 0},
                                      {"bytes", nvfp4_bytes}},
                                     {{"name", "f3"},
                                      {"kind", "resource"},
                                      {"encoding", "raw-bytes-v1"},
                                      {"offset", f3_offset},
                                      {"bytes", f3_bytes}}})}};
        const auto artifact = ninfer::test::artifact_fixture::write_fixture(directory, "records");
        std::array<ninfer::artifact::FileRange, 2> ranges{};
        {
            const Reader reader(artifact.path);
            const auto nvfp4 = reader.payload("nvfp4");
            const auto f3    = reader.payload("f3");
            ranges[0]        = {nvfp4.absolute_offset, nvfp4.data.size()};
            ranges[1]        = {f3.absolute_offset, f3.data.size()};
        }
        {
            std::fstream file(artifact.path, std::ios::binary | std::ios::in | std::ios::out);
            for (std::size_t tag = 0; tag < 2; ++tag) {
                const std::size_t record_bytes = tag == 0 ? kNvfp4Bytes : kF3Bytes;
                for (std::size_t rank = 0; rank < members[tag].size(); ++rank) {
                    std::vector<char> bytes(record_bytes);
                    for (std::size_t j = 0; j < record_bytes; ++j) {
                        bytes[j] = static_cast<char>(pattern(members[tag][rank], j));
                    }
                    file.seekp(
                        static_cast<std::streamoff>(ranges[tag].offset + rank * record_bytes));
                    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                }
            }
            file.flush();
            if (!file) { throw std::runtime_error("cannot write the record payloads"); }
        }

        constexpr std::size_t kSlots = 6;
        std::array<std::unique_ptr<std::byte, FreeDeleter>, kSlots> owners;
        std::array<std::span<std::byte>, kSlots> slots;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            owners[i].reset(static_cast<std::byte*>(
                std::aligned_alloc(Reader::direct_io_alignment, kBufferBytes)));
            if (!owners[i]) { throw std::bad_alloc(); }
            slots[i] = {owners[i].get(), kBufferBytes};
        }

        const fn::ExpertRecordSource source(artifact.path, codecs, ranges[0], ranges[1]);
        expect(source.codec_counts() ==
                   std::array<std::int32_t, 2>{static_cast<std::int32_t>(members[0].size()),
                                               static_cast<std::int32_t>(members[1].size())},
               "codec counts");

        std::mutex mutex;
        std::vector<int> seen(codecs.size(), 0);
        std::atomic<int> chunks{0};
        std::atomic<std::uint64_t> last_done{0}, last_total{0};
        const ninfer::artifact::LoadProgress progress{
            .callback = [&](std::string_view phase, std::uint64_t done, std::uint64_t total) {
                expect(phase == "experts", "progress phase");
                last_done  = done;
                last_total = total;
            }};
        std::array<std::atomic<bool>, kSlots> borrowed{};
        source.stream(
            [&](std::span<const fn::ExpertRecordView> chunk,
                std::size_t slot) -> Reader::Completion {
                expect(!borrowed.at(slot).exchange(true), "a slot is not reused while borrowed");
                chunks.fetch_add(1);
                expect(!chunk.empty(), "chunks are not empty");
                for (std::size_t k = 0; k < chunk.size(); ++k) {
                    const auto& record  = chunk[k];
                    const auto index    = static_cast<std::size_t>(record.index);
                    const bool in_range = index < codecs.size();
                    expect(in_range, "record index in range");
                    if (!in_range) { continue; }
                    const std::size_t want =
                        codecs[index] == MoeExpertCodec::Nvfp4G16 ? kNvfp4Bytes : kF3Bytes;
                    expect(record.bytes.size() == want, "record size matches its codec");
                    expect(k == 0 || (chunk[k - 1].index < record.index &&
                                      codecs[static_cast<std::size_t>(chunk[k - 1].index)] ==
                                          codecs[index]),
                           "a chunk holds ascending records of one codec");
                    bool exact = record.bytes.size() == want;
                    for (std::size_t j = 0; exact && j < want; j += 509) {
                        exact = record.bytes[j] == pattern(index, j);
                    }
                    exact = exact && record.bytes.back() == pattern(index, want - 1);
                    expect(exact, "record bytes");
                    const std::lock_guard lock(mutex);
                    ++seen[index];
                }
                return [&borrowed, slot] { borrowed.at(slot) = false; };
            },
            &progress, slots);
        expect(std::ranges::none_of(borrowed, [](const std::atomic<bool>& b) { return b.load(); }),
               "every completion ran");
        expect(std::all_of(seen.begin(), seen.end(), [](int count) { return count == 1; }),
               "every record arrives exactly once");
        expect(chunks.load() > 2, "the tensors span several chunks");
        expect(last_done == last_total && last_total == nvfp4_bytes + f3_bytes,
               "progress ends at the total");

        bool propagated = false;
        std::atomic<int> calls{0};
        try {
            source.stream(
                [&](std::span<const fn::ExpertRecordView>, std::size_t) {
                    if (calls.fetch_add(1) == 1) { throw std::runtime_error("sink failure"); }
                    return Reader::Completion{};
                },
                nullptr, slots);
        } catch (const std::runtime_error& error) {
            propagated = std::string(error.what()) == "sink failure";
        }
        expect(propagated, "a sink exception propagates");

        std::vector<MoeExpertCodec> wrong = codecs;
        wrong[0]                          = MoeExpertCodec::F3G32;
        bool rejected                     = false;
        try {
            const fn::ExpertRecordSource mismatched(artifact.path, wrong, ranges[0], ranges[1]);
            mismatched.stream([](std::span<const fn::ExpertRecordView>,
                                 std::size_t) { return Reader::Completion{}; },
                              nullptr, slots);
        } catch (const ninfer::artifact::ArtifactError&) { rejected = true; }
        expect(rejected, "a codec map that disagrees with the tensors is rejected");
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "expert record source: ok\n";
    return 0;
}
