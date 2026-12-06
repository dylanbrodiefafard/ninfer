#pragma once

#include "runtime/expert_offload/expert_directory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <span>

namespace ninfer::runtime::expert_offload {

// VRAM-only counterpart to ExpertMovement's RAM-tail exchanges. A destination is a reserved,
// unpublished slot of the source class. The placement owns addresses and keeps both sources
// published until all encoded bytes are staged, checked and copied. No VRAM address is portable
// between runtimes, including between helpers.
enum class ExpertDeviceSide : std::uint8_t { Primary, Hot, Cold };

struct ExpertDeviceRecordCopy {
    std::size_t record;
    ExpertRecordClass record_class;
    ExpertDeviceSide source, destination;
    std::uint64_t from, to;
    std::size_t bytes;
};

class ExpertDeviceMoveIo {
public:
    enum class ReadFrom { Source, Destination };

    virtual ~ExpertDeviceMoveIo()                           = default;
    virtual void read(const ExpertDeviceRecordCopy& copy, ReadFrom from, std::size_t offset,
                      std::size_t bytes)                    = 0;
    virtual void write(const ExpertDeviceRecordCopy& copy, std::size_t offset,
                       std::size_t bytes)                   = 0;
    [[nodiscard]] virtual bool poll()                       = 0;
    virtual void wait()                                     = 0;
    virtual void verify(const ExpertDeviceRecordCopy& copy) = 0;
};

// One same-class move or reciprocal exchange, one staging record and one outstanding DMA slice.
// Only the owner may publish: ready() means all writes and any requested destination checksums
// have completed. Cancel joins at most one slice without changing ownership. A fault prevents
// subsequent service.
class ExpertDeviceMovement {
public:
    static constexpr std::size_t kSliceBytes = 1U << 20;

    enum class Verification { StagedSource, DestinationReadback };

    void start(std::span<const ExpertDeviceRecordCopy> copies, Verification verification);
    void service(ExpertDeviceMoveIo& io, bool credit);
    void cancel(ExpertDeviceMoveIo& io);
    void check_failure() const;

    [[nodiscard]] bool active() const noexcept { return size_ != 0; }

    [[nodiscard]] bool ready() const noexcept { return active() && next_ == size_; }

    [[nodiscard]] bool issued() const noexcept { return slice_bytes_ != 0; }

private:
    void settle_slice() noexcept;
    void reset() noexcept;

    std::array<ExpertDeviceRecordCopy, 2> copies_{};
    std::size_t size_ = 0, next_ = 0, offset_ = 0, slice_bytes_ = 0;
    enum class Phase { Read, Write, Readback };
    Phase phase_               = Phase::Read;
    Verification verification_ = Verification::StagedSource;
    std::exception_ptr failure_;
};

} // namespace ninfer::runtime::expert_offload
