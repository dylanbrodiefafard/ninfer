#include "runtime/expert_offload/expert_device_movement.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime::expert_offload {

void ExpertDeviceMovement::start(std::span<const ExpertDeviceRecordCopy> copies,
                                 Verification verification) {
    check_failure();
    if (active() || copies.empty() || copies.size() > copies_.size() ||
        std::ranges::any_of(copies, [](const auto& copy) {
            return copy.source == copy.destination || copy.from == 0 || copy.to == 0 ||
                   copy.bytes == 0 || copy.bytes % 8 != 0;
        })) {
        throw std::logic_error("expert device movement: invalid staged transaction");
    }
    if (copies.size() == 2) {
        const auto& a = copies[0];
        const auto& b = copies[1];
        if (a.record == b.record || a.record_class != b.record_class || a.bytes != b.bytes ||
            a.source != b.destination || b.source != a.destination || a.from == b.to ||
            b.from == a.to) {
            throw std::logic_error("expert device movement: exchange needs two unpublished slots "
                                   "of the same class");
        }
    }
    std::ranges::copy(copies, copies_.begin());
    size_         = copies.size();
    verification_ = verification;
}

void ExpertDeviceMovement::settle_slice() noexcept {
    offset_ += slice_bytes_;
    slice_bytes_ = 0;
}

void ExpertDeviceMovement::reset() noexcept {
    size_ = next_ = offset_ = slice_bytes_ = 0;
    phase_                                 = Phase::Read;
}

void ExpertDeviceMovement::check_failure() const {
    if (failure_) { std::rethrow_exception(failure_); }
}

void ExpertDeviceMovement::cancel(ExpertDeviceMoveIo& io) {
    check_failure();
    try {
        if (issued()) { io.wait(); }
        reset();
    } catch (...) {
        failure_ = std::current_exception();
        throw;
    }
}

void ExpertDeviceMovement::service(ExpertDeviceMoveIo& io, bool credit) {
    check_failure();
    if (!active() || ready()) { return; }
    try {
        if (issued()) {
            if (!io.poll()) { return; }
            settle_slice();
        }
        const auto& copy = copies_[next_];
        if (offset_ == copy.bytes) {
            offset_ = 0;
            switch (phase_) {
            case Phase::Read:
                io.verify(copy);
                phase_ = Phase::Write;
                break;
            case Phase::Write:
                if (verification_ == Verification::DestinationReadback) {
                    phase_ = Phase::Readback;
                    break;
                }
                ++next_;
                phase_ = Phase::Read;
                return;
            case Phase::Readback:
                io.verify(copy);
                ++next_;
                phase_ = Phase::Read;
                return;
            }
        }
        if (!credit) { return; }
        const auto bytes = std::min(kSliceBytes, copy.bytes - offset_);
        if (phase_ == Phase::Write) {
            io.write(copy, offset_, bytes);
        } else {
            using ReadFrom = ExpertDeviceMoveIo::ReadFrom;
            io.read(copy, phase_ == Phase::Readback ? ReadFrom::Destination : ReadFrom::Source,
                    offset_, bytes);
        }
        slice_bytes_ = bytes;
    } catch (...) {
        failure_ = std::current_exception();
        throw;
    }
}

} // namespace ninfer::runtime::expert_offload
