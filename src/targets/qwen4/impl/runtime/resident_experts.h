#pragma once

// The routed-expert records of a leaf with resident experts (impl/leaf.h,
// NINFER_QWEN4_RESIDENT_EXPERTS): one VRAM region of fixed slots, an optional pinned host tail,
// and the static expert table that ops::moe_experts reads.

#include "targets/qwen4/impl/config.h"
#include "targets/qwen4/impl/load/expert_record_source.h"
#include "targets/qwen4/impl/runtime/expert_residency.h"
#include "targets/qwen4/impl/runtime/expert_route_profile.h"

#include "artifact/materializer.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"

#include "ninfer/ops/moe_expert_record.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// Which records a resident placement keeps in VRAM and which it reads from host memory.
struct ResidentExpertPlan {
    // U32 [layers, kMoeExpertMaskWords] bitset of the tail records (bit e % 32 of word e / 32 of
    // layer l's row); every bit clear when all records are resident.
    std::vector<std::uint32_t> tail;
    std::int32_t tail_records  = 0;
    std::size_t resident_bytes = 0;
    std::size_t tail_bytes     = 0;
    // Device bytes the tail store's registration may take (host_registration_device_bytes over its
    // chunks), which the plan left free beside the resident records.
    std::size_t tail_mapping_bytes = 0;
};

/**
 * Plans a resident placement from `free_bytes`, the device free bytes after the decode graphs are
 * uploaded and the record pass's read slots are registered.
 *
 * Records rank coldest first by `prior` (a lookup count per record, layer-major as `codecs`; ties
 * by record index), and the tail is the shortest coldest prefix that leaves the remaining records'
 * bytes within fixed_expert_budget(free_bytes, requested_bytes, the tail store's mapping bytes).
 * With every record resident the tail is empty and takes no mapping; requested_bytes caps the
 * resident bytes. Throws std::invalid_argument when prior and codecs differ in size or codecs is
 * not whole layers, and StartupMemoryError when the headroom and the tail's mapping do not fit
 * (fixed_expert_budget).
 */
[[nodiscard]] ResidentExpertPlan plan_resident_experts(std::span<const ops::MoeExpertCodec> codecs,
                                                       std::span<const std::uint32_t> prior,
                                                       std::size_t free_bytes,
                                                       std::optional<std::size_t> requested_bytes);

/**
 * The resident placement's storage and its expert table, I64 [kMoeExperts, layers]: entry (e, l)
 * is the 256-byte aligned address of record l * kMoeExperts + e with its codec in bit 0
 * (ops::MoeExpertBank::expert_table), either its fixed slot in the resident region or its
 * device-mapped tail copy.
 *
 * Two phases. The constructor allocates only the table, zeroed, so the Forward can capture graphs
 * that read it before the record budget is known; place() then fills every entry, once. Until
 * place() returns no Op may read records through the table. After it, the table and every record
 * are immutable for the object's lifetime, so a graph replay needs no ordering against them. Not
 * thread-safe; the device context must outlive the object.
 */
class ResidentExperts {
public:
    ResidentExperts(std::int32_t layers, cudaStream_t stream);

    ResidentExperts(const ResidentExperts&)            = delete;
    ResidentExperts& operator=(const ResidentExperts&) = delete;
    ResidentExperts(ResidentExperts&&)                 = delete;
    ResidentExperts& operator=(ResidentExperts&&)      = delete;
    ~ResidentExperts()                                 = default;

    [[nodiscard]] Tensor expert_table() const noexcept { return table_; }

    /**
     * Reads every record of `source` once through `staging`'s slots: a resident record goes from
     * its slot straight into its fixed VRAM slot on device.load_stream, a tail record into the
     * pinned tail store. Then writes the table on `stream` and synchronizes both streams.
     * plan.tail must have one bit per record of source. The tail store's registration may take at
     * most plan.tail_mapping_bytes of device memory, else StartupMemoryError. Throws
     * std::logic_error on a second call, artifact::ArtifactError when the pass misses a record,
     * and propagates I/O, allocation and CUDA failures.
     */
    void place(const ExpertRecordSource& source, const ResidentExpertPlan& plan,
               artifact::PinnedReadBuffers& staging, DeviceContext& device,
               const artifact::LoadProgress* progress);

    [[nodiscard]] std::size_t resident_bytes() const noexcept { return resident_.bytes; }

    [[nodiscard]] std::size_t tail_bytes() const noexcept {
        return tail_ ? tail_->kept_bytes() : 0;
    }

    [[nodiscard]] std::int32_t tail_records() const noexcept { return tail_records_; }

    /**
     * Fills profile's per-codec lookups, misses and miss_bytes from its decode_lookups: every
     * lookup of a tail record is a miss, one record read from host memory. Requires place() and
     * decode_lookups with one count per record; throws std::logic_error otherwise.
     */
    void attribute_lookups(ExpertRouteProfile& profile) const;

private:
    std::int32_t layers_;
    cudaStream_t stream_;
    DeviceBuffer table_storage_;
    Tensor table_;
    DeviceBuffer resident_;
    std::optional<ExpertHostStore> tail_;
    // Per record, layer-major: its codec, and the placed plan's tail bitset.
    std::vector<ops::MoeExpertCodec> codecs_;
    std::vector<std::uint32_t> tail_bits_;
    std::int32_t tail_records_ = 0;
    bool placed_               = false;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
