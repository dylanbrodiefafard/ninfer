#pragma once

// The HIP half of the Mistral 5 expert helper: the operations queued on the R9700. HIP runtime
// headers stay in expert_helper.hip.

#include "targets/mistral5/impl/runtime/expert_helper_link.h"

#include "core/expert_mailbox.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// One trunk layer of the helper's bank in its device memory: records U64 [512], the address of each
// record at home on this helper and 0 for every other expert, and the matrix scales FP32 [512][3].
struct ExpertHelperBank {
    const std::uint64_t* records = nullptr;
    const float* matrix_scales   = nullptr;
};

// The tables of the trunk's layers in the helper's bank.
using ExpertHelperBanks = std::array<ExpertHelperBank, kHelperLayers>;

// Both programs below compute from the same banks, each over a mailbox and streams of its own, so a
// round and a prefill may be in flight at once and be queued from two host threads. Neither object
// is thread-safe on its own. The mailbox, the bank tables and the streams outlive them. The tables
// are read when work runs, so they may be filled after construction.
//
// Before a constructor returns, every helper Op kernel that the object can queue has run once
// without work, so the runtime's allocations at a first execution (queue scratch, code objects) are
// part of what the owner measures before it sizes the bank. HIP failures throw. A destructor waits
// for its streams and terminates when that fails, since queued work may use the storage.

// The decode and verification rounds of one helper.
class ExpertRoundExecution {
public:
    /**
     * Instantiates one graph per entry of `round_tokens`, the packed columns of a round: for every
     * trunk layer in order the import of its request and the helper Op, which writes the answer
     * into the mailbox and publishes it, then the round's end stamp. Allocates the staging and
     * workspace of those rounds. Throws std::invalid_argument for a round outside [1,
     * view.capacity] or a capacity above kHelperRoundTokens.
     */
    ExpertRoundExecution(const ExpertMailboxView& view, const ExpertHelperBanks& banks,
                         std::span<const std::uint32_t> round_tokens, const HipStream& stream);
    ~ExpertRoundExecution();
    ExpertRoundExecution(const ExpertRoundExecution&)            = delete;
    ExpertRoundExecution& operator=(const ExpertRoundExecution&) = delete;

    // Queues the graph of a round of `tokens` columns; std::invalid_argument for one that was not
    // instantiated.
    void launch(std::uint32_t tokens);

    // The device word that is nonzero while an expert Op of a round runs
    // (ops::MoeHelperExpertsWorkspace::busy); lives as long as this object.
    [[nodiscard]] const std::uint32_t* busy() const noexcept;

    // Requested bytes of every device buffer and workspace this object holds; allocations inside
    // the runtime (graphs, queues, scratch, code objects) are not included.
    [[nodiscard]] std::size_t device_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The prefill requests of one helper.
class ExpertPrefillExecution {
public:
    // Allocates the staging and workspace of requests of up to view.ring.tokens columns. Throws
    // std::invalid_argument for a ring without kHelperPrefillEntries entries of
    // [kHelperPrefillMinTokens, kHelperPrefillMaxTokens] tokens. While `yield_while` is nonzero the
    // expert Op leaves its places on the card to other streams; null: never. The word outlives this
    // object.
    ExpertPrefillExecution(const ExpertPrefillView& view, const ExpertHelperBanks& banks,
                           const std::uint32_t* yield_while, const HipStream& stream,
                           const HipStream& response_stream);
    ~ExpertPrefillExecution();
    ExpertPrefillExecution(const ExpertPrefillExecution&)            = delete;
    ExpertPrefillExecution& operator=(const ExpertPrefillExecution&) = delete;

    // Queues one request, in publication order: import and compute on the stream, then the copy of
    // the answer and its publication on the response stream.
    void launch(const ExpertPrefillShape& shape);

    // As ExpertRoundExecution::device_bytes.
    [[nodiscard]] std::size_t device_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
