#pragma once

#include "artifact/reader.h"
#include "core/hip_device.h"
#include "runtime/expert_offload/expert_helper.h"
#include "targets/deepseek_v4_1_flash/impl/load/expert_record_file.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::ops {
class IqClampedExpertsHelperWorkspace;
}

namespace ninfer::parity {

// On a settled static helper, check exact file-plane bytes against the real bank entry once
// per record and replay the complete compact packet at its original launch extent. The replay
// borrows the immutable address and scheduling tables; it never mutates the service bank.
class StockedCopyReplay {
public:
    StockedCopyReplay(const runtime::expert_offload::ExpertHelper& helper, std::int32_t capacity,
                      std::size_t records, ops::IqExpertSchedule schedule);
    ~StockedCopyReplay();

    StockedCopyReplay(const StockedCopyReplay&)            = delete;
    StockedCopyReplay& operator=(const StockedCopyReplay&) = delete;

    // Returns whether more than one pair contributed. A byte or BF16 mismatch throws.
    [[nodiscard]] bool
    audit(const artifact::Reader& reader, std::uint32_t layer, std::size_t active_offset,
          std::span<const targets::deepseek_v4_1_flash::ExpertRecordFile> records,
          const runtime::expert_offload::JoinedA8Packet& packet);

private:
    const runtime::expert_offload::ExpertHelper& helper_;
    std::int32_t capacity_;
    std::vector<bool> read_;
    HipPinnedBuffer resident_;
    std::vector<std::byte> expected_;
    HipBuffer count_, codes_, scales_, ids_, weights_, output_;
    std::unique_ptr<ops::IqClampedExpertsHelperWorkspace> workspace_;
    HipStream stream_;
};

} // namespace ninfer::parity
