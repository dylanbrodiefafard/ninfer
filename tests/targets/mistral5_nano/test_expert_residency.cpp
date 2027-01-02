// Mistral 5 Nano expert residency on a synthetic record bank. The bank is a sparse file whose
// records carry their own index in their first and last words, so a record read from the wrong
// place, or before the copy that brings it there completes, is caught by its stamps. Random
// decode and prefill calls over three routed layers drive promotions, replacements of clean and
// exclusive records, moves out of copy slots, file reads, and copy slots that the KV pool and
// prefill calls take back and return, with the host pool below, at and above the size the used
// layers need.

#include "artifact_fixture.h"
#include "core/cuda_handles.h"
#include "core/device.h"
#include "targets/mistral5/impl/runtime/expert_residency.h"

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nano = ninfer::targets::NINFER_MISTRAL5_LEAF_NS;
using nano::ExpertResidency;
using nano::ExpertTraffic;

namespace {

constexpr std::int32_t kExperts    = ExpertResidency::kExperts;
constexpr std::size_t kRecordBytes = ExpertResidency::kRecordBytes;
constexpr std::int32_t kTopK       = nano::Geometry::moe.top_k;
constexpr std::array<std::int32_t, 3> kLayers{0, 1, nano::Geometry::mtp_routed_layer};
constexpr std::int32_t kUsedRecords = static_cast<std::int32_t>(kLayers.size()) * kExperts;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// A temporary artifact with one placeholder object, extended by a sparse record bank.
class RecordBank {
public:
    RecordBank()
        : artifact_(ninfer::test::artifact_fixture::write_fixture(
              {{"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
               {"objects",
                {{{"name", "placeholder"},
                  {"kind", "resource"},
                  {"encoding", "raw-bytes-v1"},
                  {"offset", 0},
                  {"bytes", 4096}}}}},
              "expert_bank_" + std::to_string(::getpid()))),
          range_{.offset = std::filesystem::file_size(artifact_.path),
                 .bytes  = static_cast<std::uint64_t>(ExpertResidency::kRecords) * kRecordBytes} {
        std::filesystem::resize_file(artifact_.path, range_.offset + range_.bytes);
        std::fstream file(artifact_.path, std::ios::binary | std::ios::in | std::ios::out);
        for (std::int64_t record = 0; record < ExpertResidency::kRecords; ++record) {
            const std::uint64_t begin =
                range_.offset + static_cast<std::uint64_t>(record) * kRecordBytes;
            for (const std::uint64_t at : {begin, begin + kRecordBytes - sizeof(record)}) {
                file.seekp(static_cast<std::streamoff>(at));
                file.write(reinterpret_cast<const char*>(&record), sizeof(record));
            }
        }
        file.close();
        if (!file) { throw std::runtime_error("cannot write the record bank"); }
    }

    [[nodiscard]] nano::ExpertRecordFile file() const {
        return {.path = artifact_.path, .range = range_};
    }

private:
    ninfer::test::artifact_fixture::TemporaryArtifact artifact_;
    ninfer::artifact::FileRange range_;
};

// Reads the stamps of the record each routed expert is served from, on `stream` after the
// deferral's event, as moe_experts does.
void check_operands(const nano::PreparedExperts& prepared, std::int32_t layer,
                    const std::vector<std::int32_t>& ids, cudaStream_t stream,
                    const std::string& what) {
    std::array<std::int64_t, kExperts> table{};
    std::array<std::int64_t, kExperts> slots{};
    CUDA_CHECK(cudaMemcpyAsync(table.data(), prepared.table.data, sizeof(table),
                               cudaMemcpyDeviceToHost, stream));
    if (prepared.deferred) {
        CUDA_CHECK(cudaMemcpyAsync(slots.data(), prepared.deferral.slots.data, sizeof(slots),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (prepared.deferred) { CUDA_CHECK(cudaStreamWaitEvent(stream, prepared.deferral.ready, 0)); }
    std::vector<std::array<std::int64_t, 2>> stamps(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto e               = static_cast<std::size_t>(ids[i]);
        const std::int64_t address = slots[e] != 0 ? slots[e] : table[e];
        if (address == 0) {
            expect(false, what + ": expert " + std::to_string(ids[i]) + " has no address");
            return;
        }
        // The operands hold device addresses as integers.
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto* record = reinterpret_cast<const std::byte*>(address);
        CUDA_CHECK(cudaMemcpyAsync(&stamps[i][0], record, sizeof(std::int64_t), cudaMemcpyDefault,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(&stamps[i][1], record + kRecordBytes - sizeof(std::int64_t),
                                   sizeof(std::int64_t), cudaMemcpyDefault, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const std::int64_t record = std::int64_t{layer} * kExperts + ids[i];
        if (stamps[i][0] != record || stamps[i][1] != record) {
            expect(false, what + ": record " + std::to_string(record) + " reads as " +
                              std::to_string(stamps[i][0]) + "/" + std::to_string(stamps[i][1]));
            return;
        }
    }
}

struct Scenario {
    std::string name;
    std::int32_t vram_slots;
    std::int32_t copy_slots;
    std::int32_t host_slots;
};

nano::ExpertResidencyStats run(const RecordBank& bank, const Scenario& scenario) {
    constexpr std::int32_t kScratch = 40;
    const ninfer::DeviceBuffer pages(static_cast<std::size_t>(scenario.copy_slots + kScratch) *
                                     kRecordBytes);
    std::vector<std::byte*> addresses;
    addresses.reserve(pages.bytes / kRecordBytes);
    for (std::int32_t c = 0; c < scenario.copy_slots + kScratch; ++c) {
        addresses.push_back(static_cast<std::byte*>(pages.p) +
                            static_cast<std::size_t>(c) * kRecordBytes);
    }
    const std::span<std::byte* const> kv =
        std::span(addresses).first(static_cast<std::size_t>(scenario.copy_slots));
    const std::span<std::byte* const> scratch = std::span(addresses).subspan(kv.size());
    ExpertResidency experts(bank.file(), scenario.vram_slots, scenario.host_slots,
                            nano::MtpExecution::Enabled, kv, scratch);
    const ninfer::CudaStream stream;
    const ninfer::CudaStream side;
    std::mt19937 random(20261225);
    // Squaring a uniform draw skews routes toward low ids, so scores separate as real routes do.
    const auto expert = [&] {
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(random);
        return std::min(kExperts - 1, static_cast<std::int32_t>(u * u * kExperts));
    };
    const std::int32_t lent = scenario.copy_slots / 2;
    bool borrowed           = false;
    for (std::int32_t call = 0; call < 450 && failures == 0; ++call) {
        if (lent > 0 && call % 60 == 59) {
            // The KV pool writes a borrowed slot as soon as the borrow returns.
            if (borrowed) {
                experts.return_copy_slots(0, lent);
            } else {
                experts.borrow_copy_slots(0, lent, stream.get());
                CUDA_CHECK(cudaMemsetAsync(
                    pages.p, 0xff, static_cast<std::size_t>(lent) * kRecordBytes, stream.get()));
            }
            borrowed = !borrowed;
        }
        const std::int32_t layer = kLayers[static_cast<std::size_t>(call) % kLayers.size()];
        const bool prefill       = call % 50 == 49;
        std::vector<std::int32_t> routes(static_cast<std::size_t>(kTopK) * (prefill ? 4096 : 6));
        std::ranges::generate(routes, expert);
        if (prefill) {
            // The call writes the scratch slots it takes as soon as it has started.
            const std::int32_t taken = call % 100 == 99 ? kScratch : kScratch / 4;
            experts.begin_prefill(taken, stream.get());
            CUDA_CHECK(cudaMemsetAsync(scratch.front(), 0xff,
                                       static_cast<std::size_t>(taken) * kRecordBytes,
                                       stream.get()));
        } else {
            experts.begin_round();
        }
        const nano::PreparedExperts prepared =
            experts.prepare(layer, routes, prefill ? ExpertTraffic::Prefill : ExpertTraffic::Decode,
                            stream.get(), side.get());
        std::ranges::sort(routes);
        routes.erase(std::ranges::unique(routes).begin(), routes.end());
        check_operands(prepared, layer, routes, stream.get(),
                       scenario.name + " call " + std::to_string(call));
    }
    return experts.stats();
}

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "SKIP: no CUDA device\n";
            return 77;
        }
        const RecordBank bank;
        constexpr std::int32_t kSpares = ExpertResidency::kSpareSlots;
        const nano::ExpertResidencyStats small =
            run(bank, {"small host pool", kSpares + 200, 60, 700});
        expect(small.file_reads > 0 && small.decode_evictions > 0,
               "a small host pool reads the file and evicts");
        const nano::ExpertResidencyStats no_copies =
            run(bank, {"no lent extents", kSpares + 200, 0, kUsedRecords});
        expect(no_copies.decode_evictions > 0, "exclusive records are evicted");
        const nano::ExpertResidencyStats copies =
            run(bank, {"copy slots", kSpares + 200, 120, kUsedRecords});
        expect(copies.decode.copy_hits > 0, "copy slots serve decode calls");
        expect(copies.decode_evictions * 4 < copies.decode.promotions,
               "clean records take most replacements: " + std::to_string(copies.decode_evictions) +
                   " evictions for " + std::to_string(copies.decode.promotions) + " promotions");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "PASS\n"; }
    return failures == 0 ? 0 : 1;
}
