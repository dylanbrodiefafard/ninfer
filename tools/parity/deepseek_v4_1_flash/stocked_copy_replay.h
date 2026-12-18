#pragma once

#include "artifact/reader.h"
#include "core/hip_device.h"
#include "ninfer/ops/iq_expert_record.h"
#include "runtime/expert_offload/expert_helper.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace ninfer::ops {
class IqClampedExpertsHelperWorkspace;
}

namespace ninfer::parity {

// Replays one joined A8 column on the same helper with fresh artifact data. Scratch holds at
// most six records. The result is exact at the BF16 boundary: the qualified standalone Op is
// independent of compact occupancy and does not use the service bank, importer, or mapped reply.
class StockedCopyReplay {
public:
    StockedCopyReplay(std::string_view pci, std::size_t record_bytes);
    ~StockedCopyReplay();

    StockedCopyReplay(const StockedCopyReplay&)            = delete;
    StockedCopyReplay& operator=(const StockedCopyReplay&) = delete;

    struct RecordOffsets {
        std::uint64_t gate_up, down;
    };

    // The caller validates packet IDs against the compact layer's local-to-file mapping.
    // Both it and the packet are borrowed until the replay stream settles. I/O and HIP failures
    // propagate.
    [[nodiscard]] bool matches(const artifact::Reader& reader, ops::IqExpertCodecPair codecs,
                               std::span<const RecordOffsets> records,
                               const runtime::expert_offload::JoinedA8Packet& packet,
                               std::size_t row);

private:
    struct Row;
    HipDevice device_;
    HipPinnedBuffer host_;
    HipBuffer records_;
    HipBuffer input_;
    HipBuffer output_;
    std::unique_ptr<ops::IqClampedExpertsHelperWorkspace> workspace_;
    HipStream stream_;
};

} // namespace ninfer::parity
