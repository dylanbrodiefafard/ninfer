#pragma once

// Narrow HIP graph owner used only by the optional expert helper. Runtime headers remain private
// to expert_helper.hip, never a target Program/Forward or ordinary CUDA Ops.
#include "core/expert_mailbox.h"
#include "ninfer/ops/iq_expert_record.h"
#include "runtime/expert_offload/helper_round_split.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer::runtime::expert_offload {
struct PrefillDmaTrace;
[[nodiscard]] std::string_view expert_helper_toolchain() noexcept;

// One MoE layer's bank as ops::moe_helper_experts reads it: the layer's 512 table entries
// (address | codec, or 0), its matrix scales and its F3 books.
struct ExpertHelperBank {
    const std::uint64_t* records = nullptr;
    const float* matrix_scales   = nullptr;
    std::array<std::uint32_t, 3> f3_books{};
};

// One IQ layer's compact record-address table (0 outside the bank) and its codec pair.
struct IqHelperBank {
    struct Schedule {
        ops::IqExpertCodecPair codecs;
        const std::int32_t* row_codecs = nullptr;
        ops::IqCodecSlots slots{}; // of row_codecs
        ops::IqCodecCounts gate_up{}, down{};
    };

    const std::uint64_t* records = nullptr;
    std::int32_t width           = ops::kIqExpertsPerLayer;
    Schedule decode, prefill;
};

// Every geometry layer's bank, of the model's family.
using ExpertHelperBanks = std::variant<std::vector<ExpertHelperBank>, std::vector<IqHelperBank>>;

// Writes table[code] = entry on `stream` with one thread: the bank-table entry of a record that
// adaptive residency moved into (entry = bank address | codec) or out of (entry = 0) the helper's
// bank. The stream's later rounds read the entry; the caller orders the record's bank copy before
// the write (HipEvent::wait on the same stream). table holds `entries` entries and code indexes
// it; std::invalid_argument otherwise. Launch failures throw HipError.
void write_expert_bank_entry(std::uint64_t* table, std::size_t entries, std::int32_t code,
                             std::uint64_t entry, const HipStream& stream);

// Qualification only: keeps `stream` busy for `ticks` of the constant wall clock (wall_clock64)
// with one thread, so work queued behind it starts later. Launch failures throw HipError.
void hold_stream(const HipStream& stream, std::uint64_t ticks);

// Qualification only: writes to *out, on `stream`, the expert_record_checksum of the `bytes`-byte
// record the bank table names for `code` (0 for an empty entry), read by a helper kernel through
// the R9700's caches as the expert kernels read it. Ordered after the stream's earlier bank-entry
// writes and rounds. std::invalid_argument for a null pointer, a code outside the table's
// `entries` or a size that is not a positive multiple of 8; launch failures throw HipError.
void launch_bank_record_checksum(const std::uint64_t* table, std::size_t entries, std::int32_t code,
                                 std::size_t bytes, std::uint64_t* out, const HipStream& stream);

class ExpertHelperExecution {
public:
    // Instantiates one decode graph of a layer program per geometry layer for every round width
    // T = batch * width, batch in [1, lanes] and width in [1, round_width], and one graph of two
    // programs per layer for every pipelined round shape (helper_round_pipelined under
    // `pipeline`, MoE only), keyed by (T, F) with F the first half's columns: per layer, the first
    // half on the primary ring, then the second half on the split ring, followed by the round-end
    // timestamp. mailbox.capacity must equal lanes * round_width; `split` is the split ring's
    // view, required exactly when some shape is pipelined. banks holds one bank per geometry
    // layer, of the family the helper Op serves. prefill_tokens is the token capacity of one
    // prefill request, in [49, 4096] (MoE) or [1, 4096] (IQ); the prefill workspace and planes are
    // allocated for it. Construction then executes every helper Op kernel of those graphs and of
    // prefill once, with no work, so the runtime's first-execution allocations precede the
    // owner's measurement.
    ExpertHelperExecution(ExpertMailboxView mailbox, std::optional<ExpertMailboxView> split,
                          ExpertPrefillView prefill, const ExpertHelperBanks& banks,
                          std::int32_t lanes, std::int32_t round_width, HelperPipeline pipeline,
                          const HipStream& stream, const HipStream& prefill_response_stream,
                          bool mixed_envelope = false);
    ~ExpertHelperExecution();
    ExpertHelperExecution(const ExpertHelperExecution&)            = delete;
    ExpertHelperExecution& operator=(const ExpertHelperExecution&) = delete;
    // Launches the graph of a round of `tokens` columns whose first half has first_tokens columns
    // (0: unsplit).
    void launch(std::uint32_t tokens, std::uint32_t first_tokens);
    // Imports and computes on the fixed stream; the response stream exports the BF16 return
    // and publishes its ticket after compute. Requests are launched in publication order, each
    // after its CUDA publication was enqueued; seal_prefill_round records response completion.
    void launch_prefill(const ExpertPrefillShape& shape, std::uint64_t round = 0,
                        PrefillDmaTrace* trace = nullptr);
    [[nodiscard]] bool mixed_prefill(std::uint32_t layer) const;
    void seal_prefill_round();
    // Requested bytes of every device buffer and workspace this object allocated, prefill
    // included; runtime-internal allocations (graphs, queues, scratch, code objects) excluded.
    [[nodiscard]] std::size_t device_bytes() const noexcept;
    // Device bytes of the prefill workspace and planes.
    [[nodiscard]] std::size_t prefill_device_bytes() const noexcept;
    [[nodiscard]] const IqHelperBank& iq_decode_bank(std::uint32_t layer) const;
    // Joins a sealed round's completion event; no CPU polling tax.
    void join();
    // All streams used by the round must already have synchronized successfully. Retires
    // pending-event bookkeeping after an external drain without another fallible runtime call.
    void retire_joined_round() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ninfer::runtime::expert_offload
