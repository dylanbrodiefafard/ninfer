#pragma once

#include "artifact/binder.h"
#include "core/arena.h"
#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

// The production slots of Reader::stream: one pinned, 4096-aligned allocation of
// Reader::stream_slot_count slots of Reader::stream_slot_bytes, each with a CUDA event that
// releases it after the device copies read from it. One contiguous block lets another runtime
// register all slots at once (block()). One instance serves one load phase at a time.
// Construction throws on a pinned allocation or CUDA event failure.
class PinnedReadBuffers {
public:
    PinnedReadBuffers();
    ~PinnedReadBuffers();
    PinnedReadBuffers(const PinnedReadBuffers&)            = delete;
    PinnedReadBuffers& operator=(const PinnedReadBuffers&) = delete;

    [[nodiscard]] Reader::StreamSlots slots() const noexcept { return slots_; }

    // Every slot, in slot order, as one span.
    [[nodiscard]] std::span<std::byte> block() const noexcept;

    // Records the slot's event on stream after the copies just enqueued from that slot and
    // returns the completion that blocks the host until they finish. This object must outlive
    // the completion.
    [[nodiscard]] Reader::Completion release_after_copies(std::size_t slot, cudaStream_t stream);

private:
    struct EventDestroyer;

    PinnedHostBuffer block_;
    std::vector<std::span<std::byte>> slots_;
    std::vector<std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, EventDestroyer>> events_;
};

struct LoadProgress {
    std::function<void(std::string_view, std::uint64_t, std::uint64_t)> callback;
};

struct MaterializationStats {
    std::uint64_t file_bytes              = 0;
    std::uint64_t h2d_bytes               = 0;
    std::uint64_t device_capacity_bytes   = 0;
    std::uint64_t mapped_host_bytes       = 0;
    std::uint64_t retained_resource_bytes = 0;
    std::uint64_t peak_staging_bytes      = 0;
    std::size_t tensor_count              = 0;
    std::size_t resource_count            = 0;
    double upload_seconds                 = 0.0;
};

class MaterializedArtifact {
public:
    MaterializedArtifact()                                           = default;
    ~MaterializedArtifact()                                          = default;
    MaterializedArtifact(MaterializedArtifact&&) noexcept            = default;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept = default;
    MaterializedArtifact(const MaterializedArtifact&)                = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&)     = delete;

    void* device_data(ObjectHandle handle) const;
    std::span<const std::byte> resource_bytes(ObjectHandle handle) const;
    std::vector<std::byte> take_resource_bytes(ObjectHandle handle);

    const MaterializationStats& stats() const noexcept { return stats_; }

    DeviceArena& device_arena();

private:
    friend MaterializedArtifact materialize(const Reader&, const MaterializationPlan&,
                                            DeviceContext&, LoadProgress*);

    struct ObjectStorage {
        void* device = nullptr;
        std::vector<std::byte> resource;
    };

    std::unique_ptr<DeviceArena> device_arena_;
    std::unique_ptr<PinnedHostBuffer> mapped_host_;
    std::vector<ObjectStorage> objects_;
    MaterializationStats stats_;
};

MaterializedArtifact materialize(const Reader& reader, const MaterializationPlan& plan,
                                 DeviceContext& device, LoadProgress* progress = nullptr);

} // namespace ninfer::artifact
