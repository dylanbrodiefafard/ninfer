#include "runtime/expert_offload/expert_helper_upload.h"
#include "runtime/expert_offload/expert_helper_placement.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::runtime::expert_offload;

namespace {
void check_stocked_prefix() {
    constexpr std::size_t kStocked  = 4096;
    constexpr std::size_t kReserved = kStocked + 1024;
    constexpr std::array parts{ExpertUploadPart{1024, 3072}, ExpertUploadPart{0, 1024}};
    verify_stocked_upload(parts, kStocked);
    const auto rejects = [](std::span<const ExpertUploadPart> intervals, std::size_t bytes) {
        try {
            verify_stocked_upload(intervals, bytes);
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    constexpr std::array gap{ExpertUploadPart{0, 1024}, ExpertUploadPart{2048, 2048}};
    constexpr std::array overlap{ExpertUploadPart{0, 3072}, ExpertUploadPart{2048, 2048}};
    if (!rejects(parts, kReserved) || !rejects(gap, kStocked) || !rejects(overlap, kStocked)) {
        throw std::runtime_error("stocked upload did not require exact prefix coverage");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--cpu") {
            check_stocked_prefix();
            return 0;
        }
        if (argc != 1) {
            throw std::invalid_argument("usage: ninfer_flash_next_helper_upload_test [--cpu]");
        }
        HipDevice device("0000:13:00.0");
        HipStream stream;

        struct Upload {
            std::span<const std::byte> source;
            std::size_t destination_offset;
        };

        // The records lie in one page-aligned host region, as the loader's read slots do; it is
        // registered with HIP once for every uploader below, which DMA straight from it.
        constexpr std::size_t kRecords = 7;
        constexpr std::size_t kRegion =
            kRecords * static_cast<std::size_t>(ops::kMoeNvfp4RecordBytes);
        const std::unique_ptr<std::byte, decltype(&std::free)> region(
            static_cast<std::byte*>(std::aligned_alloc(4096, kRegion)), &std::free);
        if (!region) { throw std::bad_alloc(); }
        const std::span<std::byte> source_region(region.get(), kRegion);
        const HipHostRegistration registration(source_region.data(), source_region.size());
        std::vector<Upload> uploads;
        std::size_t bytes = 0;
        for (std::size_t record = 0; record < kRecords; ++record) {
            const auto size = static_cast<std::size_t>(record % 2 == 0 ? ops::kMoeF3RecordBytes
                                                                       : ops::kMoeNvfp4RecordBytes);
            const std::span<std::byte> data = source_region.subspan(bytes, size);
            for (std::size_t i = 0; i < size; ++i) {
                data[i] = static_cast<std::byte>((i * 71 + record * 113) & 255);
            }
            uploads.push_back({data, bytes});
            bytes += size;
        }
        constexpr std::size_t kSpareBytes = 4096;
        HipBuffer destination(bytes + kSpareBytes);
        const std::span stocked_prefix(static_cast<std::byte*>(destination.data()), bytes);
        hip_zero(destination.data(), destination.size(), stream);
        stream.synchronize();
        // Records arrive in any order, as the loader's file order differs from the bank layout;
        // a fence after each pair releases the pair's sources.
        // One registration of the region exists at a time: every uploader below is scoped.
        const auto result = [&] {
            ExpertHelperUploader uploader(stocked_prefix, stream, uploads.size(), source_region, 2);
            for (std::size_t i = uploads.size(); i-- > 0;) {
                const std::uint64_t checksum =
                    uploader.add(i, uploads[i].source, uploads[i].destination_offset);
                if (checksum != expert_record_checksum(uploads[i].source)) {
                    throw std::runtime_error("helper upload returned a wrong CPU checksum");
                }
                if (i % 2 == 0) {
                    uploader.fence(i / 2 % 2);
                    uploader.wait_fence(i / 2 % 2);
                }
            }
            return uploader.finish();
        }();
        std::vector<std::byte> actual(destination.size());
        hip_copy_to_host(actual.data(), destination.data(), actual.size(), stream);
        stream.synchronize();
        std::size_t expected_bytes = 0;
        for (const auto& record : uploads) {
            if (std::memcmp(actual.data() + record.destination_offset, record.source.data(),
                            record.source.size()) != 0) {
                throw std::runtime_error("helper upload byte mismatch");
            }
            expected_bytes += record.source.size();
        }
        for (const std::byte spare : std::span(actual).subspan(bytes)) {
            if (spare != std::byte{0}) {
                throw std::runtime_error("helper upload changed spare bytes");
            }
        }
        if (result.bytes != expected_bytes || result.parts != 7) {
            throw std::runtime_error("helper upload byte accounting mismatch");
        }
        bool invalid = false;
        try {
            ExpertHelperUploader bad(stocked_prefix, stream, 1, source_region, 1);
            static_cast<void>(bad.add(0, uploads.front().source, 1));
        } catch (const std::invalid_argument&) { invalid = true; }
        if (!invalid) { throw std::runtime_error("helper upload accepted misaligned record"); }
        // Repeated ordinal, overlapping destinations and a missing record are all rejected.
        const auto rejects = [&](auto&& body) {
            try {
                body();
            } catch (const std::invalid_argument&) {
                return true;
            } catch (const std::logic_error&) { return true; }
            return false;
        };
        if (!rejects([&] {
                ExpertHelperUploader repeated(stocked_prefix, stream, 2, source_region, 1);
                static_cast<void>(repeated.add(0, uploads[0].source, 0));
                static_cast<void>(repeated.add(0, uploads[0].source, 0));
            })) {
            throw std::runtime_error("helper upload accepted a repeated record");
        }
        if (!rejects([&] {
                ExpertHelperUploader overlap(stocked_prefix, stream, 2, source_region, 1);
                static_cast<void>(overlap.add(0, uploads[0].source, 0));
                static_cast<void>(overlap.add(1, uploads[0].source, 256));
                static_cast<void>(overlap.finish());
            })) {
            throw std::runtime_error("helper upload accepted overlapping destinations");
        }
        if (!rejects([&] {
                ExpertHelperUploader missing(stocked_prefix, stream, 2, source_region, 1);
                static_cast<void>(missing.add(0, uploads[0].source, 0));
                static_cast<void>(missing.finish());
            })) {
            throw std::runtime_error("helper upload finished with a missing record");
        }
        if (!rejects([&] {
                ExpertHelperUploader short_upload(stocked_prefix, stream, 1, source_region, 1);
                static_cast<void>(short_upload.add(0, uploads[0].source, 0));
                static_cast<void>(short_upload.finish());
            })) {
            throw std::runtime_error("helper upload accepted incomplete prefix coverage");
        }
        // A source outside the registered region is rejected before any transfer.
        {
            std::vector<std::byte> outside(uploads[0].source.begin(), uploads[0].source.end());
            ExpertHelperUploader stray(stocked_prefix, stream, 1, source_region, 1);
            bool rejected = false;
            try {
                static_cast<void>(stray.add(0, outside, 0));
            } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) { throw std::runtime_error("helper upload accepted a stray source"); }
        }
        // settle() leaves the stream idle and poisons the upload: no later add or finish.
        {
            ExpertHelperUploader settled(stocked_prefix, stream, 2, source_region, 1);
            static_cast<void>(settled.add(0, uploads[0].source, 0));
            settled.settle();
            if (!stream.ready()) { throw std::runtime_error("settle left the stream busy"); }
            bool add_failed = false, finish_failed = false;
            try {
                static_cast<void>(settled.add(1, uploads[1].source, uploads[1].destination_offset));
            } catch (const HipError&) { add_failed = true; }
            try {
                static_cast<void>(settled.finish());
            } catch (const HipError&) { finish_failed = true; }
            if (!add_failed || !finish_failed) {
                throw std::runtime_error("a settled upload accepted more work");
            }
        }
        std::printf("upload records=%zu bytes=%zu elapsed=%.6f checksum=ok exact-readback=ok "
                    "untouched-spares=ok stray-source=rejected settle=ok\n",
                    result.parts, result.bytes, result.elapsed_seconds);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
