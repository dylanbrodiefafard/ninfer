#pragma once

// Copies of a helper's bank records into host memory while rounds and prefill steps run, from where
// the primary mirrors records that have no copy in host RAM. Implemented for the R9700 by
// ExpertHelper; this header needs no HIP.

#include "targets/mistral5/impl/leaf_namespace.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Buffers per helper, and so the copies under way at once.
inline constexpr std::size_t kExpertBankCopies = 8;

/**
 * One thread at a time, beside any open round or prefill step: the copies run on a stream of their
 * own. A call may throw HipError, after which the helper is unusable.
 */
class ExpertBankReader {
public:
    ExpertBankReader()                                   = default;
    ExpertBankReader(const ExpertBankReader&)            = delete;
    ExpertBankReader& operator=(const ExpertBankReader&) = delete;
    virtual ~ExpertBankReader()                          = default;

    // Host memory of one record, pinned for the primary's copies, too; buffer < kExpertBankCopies.
    [[nodiscard]] virtual const std::byte* buffer(std::size_t buffer) const = 0;

    // Queues the copy of the bank's `record`, a trunk record at home on this helper, into the
    // buffer. The caller has seen every earlier use of the buffer complete.
    virtual void read(std::size_t buffer, std::int32_t record) = 0;
    // Whether the last read into the buffer is complete. Never waits.
    [[nodiscard]] virtual bool arrived(std::size_t buffer) = 0;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
