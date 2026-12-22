#pragma once

#include "core/hip_device.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::runtime::expert_offload {

// One immutable part of a record resident in a helper bank and the checksum its upload verified
// (expert_record_checksum).
struct ExpertBankPart {
    std::size_t record; // layer-major record index
    std::size_t part;   // part of expert_record_parts
    std::size_t offset; // bytes from the bank's base
    std::size_t bytes;
    std::uint64_t checksum;
};

/**
 * Rechecks the parts of one static helper bank against their upload checksums, one part per step,
 * in a cycle. A step queues one checksum kernel over the part and the copy of its result on
 * the helper's execution stream, so a round that starts meanwhile waits for at most that kernel.
 *
 * One host thread calls it, at boundaries without an active round, with the helper's device
 * current. The bank, whose bytes never change, and the stream outlive the object. HIP failures and
 * a part unfinished after 30 s throw HipError.
 */
class ExpertBankCheck {
public:
    // `parts` is not empty.
    ExpertBankCheck(std::span<const std::byte> bank, const HipStream& stream,
                    std::vector<ExpertBankPart> parts);
    // Joins a queued part; after a failed join the result buffers are kept until process exit.
    ~ExpertBankCheck();
    ExpertBankCheck(const ExpertBankCheck&)            = delete;
    ExpertBankCheck& operator=(const ExpertBankCheck&) = delete;

    struct Outcome {
        const ExpertBankPart* part; // valid for the object's lifetime
        bool matches;
    };

    // Takes the outcome of the part queued by an earlier step, if it has finished, and queues the
    // next part unless one is still running. A mismatch queues nothing.
    [[nodiscard]] std::optional<Outcome> step();
    // Checks `part` again and waits for the result. After a mismatch this tells stored damage
    // from a single wrong read. It first reads other parts of twice the card's largest cache, so
    // that this read comes from memory and not from a cached copy of the wrong bytes.
    [[nodiscard]] bool matches_in_memory(const ExpertBankPart& part);

    // Qualification only: the next outcome a step takes is a mismatch whatever the bytes are.
    void inject_wrong_read() noexcept { wrong_read_ = true; }

private:
    void queue(const ExpertBankPart& part);
    [[nodiscard]] bool result_matches(const ExpertBankPart& part) const noexcept;

    std::span<const std::byte> bank_;
    const HipStream& stream_;
    std::vector<ExpertBankPart> parts_;
    std::size_t next_ = 0;
    std::unique_ptr<HipBuffer> device_result_;
    std::unique_ptr<HipPinnedBuffer> host_result_;
    HipEvent done_;
    const ExpertBankPart* queued_ = nullptr;
    bool wrong_read_              = false;
    std::chrono::steady_clock::time_point deadline_;
};

} // namespace ninfer::runtime::expert_offload
