#pragma once

// Reads routed-expert records straight from the artifact by their documented place
// (ExpertRecordFile, impl/model_view.h), independently of the code under test.

#include "targets/mistral5/impl/model_view.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::test::mistral5_nano {

class RecordReader {
public:
    static constexpr std::size_t kRecordBytes = targets::mistral5_nano::Geometry::moe.record_bytes(
        targets::mistral5_nano::Geometry::moe.base_codec());

    explicit RecordReader(const targets::mistral5_nano::ExpertRecordFile& file)
        : offset_(file.range.offset), fd_(::open(file.path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ < 0) { throw std::runtime_error("cannot open the artifact"); }
    }

    ~RecordReader() { static_cast<void>(::close(fd_)); }

    RecordReader(const RecordReader&)            = delete;
    RecordReader& operator=(const RecordReader&) = delete;

    void read(std::size_t layer, std::size_t expert, std::byte* to) const {
        constexpr auto kExperts =
            static_cast<std::uint64_t>(targets::mistral5_nano::Geometry::moe.experts);
        const std::uint64_t offset = offset_ + (layer * kExperts + expert) * kRecordBytes;
        for (std::size_t done = 0; done < kRecordBytes;) {
            const ssize_t got =
                ::pread(fd_, to + done, kRecordBytes - done, static_cast<off_t>(offset + done));
            if (got <= 0) { throw std::runtime_error("cannot read a record"); }
            done += static_cast<std::size_t>(got);
        }
    }

private:
    std::uint64_t offset_;
    int fd_;
};

} // namespace ninfer::test::mistral5_nano
