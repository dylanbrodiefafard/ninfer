#pragma once

// The M1 routed-expert residency of the Mistral 5 family (plans/mistral5-nano.md, Section 6.1):
// one durable copy of every record stays in the artifact file; a fixed set of records is read once
// into static VRAM slots, and every other record a MoE call routes to is read from the file with
// O_DIRECT into a VRAM miss pool just before that call. It serves the eager forward pass of one
// sequence; the pinned host tail and flex cache of Section 6 replace the per-call reads.

#include "targets/mistral5/impl/model_view.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

// Cumulative miss reads since construction.
struct ExpertReadStats {
    std::uint64_t records = 0;
    std::uint64_t bytes   = 0;
    double seconds        = 0.0;
};

class ExpertResidency {
public:
    static constexpr std::int32_t kExperts = Geometry::moe.experts;
    static constexpr std::size_t kRecordBytes =
        Geometry::moe.record_bytes(Geometry::moe.base_codec());

    /**
     * Reads `static_slots` records into one VRAM allocation, assigned round-robin over the MoE
     * blocks in ascending expert id (record r is MoE block r % moe_blocks, expert r / moe_blocks),
     * and allocates a miss pool large enough for every remaining expert of the least-covered
     * block. No placement prior exists yet, so the static set is not chosen by traffic. Requires
     * 0 <= static_slots <= moe_blocks * E. Opens its own Reader on file.path; throws
     * artifact::ArtifactError on a short or failed read and propagates allocation and CUDA
     * failures. Returns after every static record is in place.
     */
    ExpertResidency(const ExpertRecordFile& file, std::int32_t static_slots);

    ExpertResidency(const ExpertResidency&)            = delete;
    ExpertResidency& operator=(const ExpertResidency&) = delete;

    /**
     * Makes every expert in `expert_ids` (one MoE call's routed ids, values in [0,E), any order,
     * duplicates allowed) readable for MoE block `moe_block` and returns the device expert table
     * I64 [E] for its MoeExpertBank. Records of non-static experts are read from the file into the
     * miss pool and copied to the device before this returns; the table is copied on `stream`.
     *
     * Preconditions: the host synchronized `stream` after the previous call's table copy and
     * after every reader of the previous call's miss-pool records (the forward pass reads the ids
     * after such a synchronization). The returned table and pool records stay valid until the next
     * call. Throws std::invalid_argument for an id or block out of range and propagates read and
     * CUDA failures.
     */
    [[nodiscard]] Tensor prepare(std::int32_t moe_block, std::span<const std::int32_t> expert_ids,
                                 cudaStream_t stream);

    [[nodiscard]] std::int32_t static_slots() const noexcept { return static_slots_; }

    [[nodiscard]] std::int32_t pool_slots() const noexcept { return pool_slots_; }

    [[nodiscard]] const ExpertReadStats& read_stats() const noexcept { return stats_; }

private:
    // `count` consecutive records starting at global record `first`, copied to `destination`.
    struct RecordRun {
        std::int64_t first     = 0;
        std::int64_t count     = 0;
        std::byte* destination = nullptr;
    };

    // Reads every run with Reader::stream and copies each chunk to its destination before the
    // chunk's slot is reused; returns after every copy has completed.
    void read_runs(std::span<const RecordRun> runs);

    artifact::Reader reader_;
    artifact::FileRange records_;
    std::int32_t static_slots_ = 0;
    std::int32_t pool_slots_   = 0;
    DeviceBuffer static_records_;
    DeviceBuffer pool_records_;
    DeviceBuffer table_;
    // Per MoE block, each expert's static-slot address, or 0 when it is not static.
    std::vector<std::array<std::uint64_t, kExperts>> static_address_;
    // Reader::stream slots and the host table staging, both pinned for asynchronous copies.
    PinnedHostBuffer stream_slots_;
    PinnedHostBuffer table_staging_;
    ExpertReadStats stats_;
};

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
