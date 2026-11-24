#pragma once

#include "artifact/binder.h"
#include "core/arena.h"
#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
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
    MaterializedArtifact();
    ~MaterializedArtifact();
    MaterializedArtifact(MaterializedArtifact&&) noexcept;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept;
    MaterializedArtifact(const MaterializedArtifact&)            = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&) = delete;

    void* device_data(ObjectHandle handle) const;
    std::span<const std::byte> resource_bytes(ObjectHandle handle) const;
    std::vector<std::byte> take_resource_bytes(ObjectHandle handle);

    // file_bytes and upload_seconds are complete only after finish_streaming() has succeeded; the
    // other fields are final once the object is returned by prepare.
    const MaterializationStats& stats() const noexcept { return stats_; }

    DeviceArena& device_arena();

    // Waits for tensor contents and finalizes transfer statistics, or propagates the load error.
    // Only the constructing thread may call this; it is a no-op after a successful join. A failed
    // join is sticky: every later call rethrows the load error and streaming_pending() stays true.
    void finish_streaming() const;

    // Joins if the stream has already ended (propagating its error) and returns whether
    // streaming is still pending; never blocks.
    [[nodiscard]] bool poll_streaming() const;

    [[nodiscard]] bool streaming_pending() const noexcept { return stream_task_ != nullptr; }

private:
    friend MaterializedArtifact materialize(const Reader&, const MaterializationPlan&,
                                            DeviceContext&, LoadProgress*);
    friend MaterializedArtifact start_materialization(const Reader&, const MaterializationPlan&,
                                                      DeviceContext&, const LoadProgress*);
    static MaterializedArtifact prepare(const Reader&, const MaterializationPlan&, DeviceContext&,
                                        const LoadProgress*, std::launch);
    struct StreamTask;

    struct ObjectStorage {
        void* device = nullptr;
        std::vector<std::byte> resource;
    };

    std::unique_ptr<DeviceArena> device_arena_;
    std::unique_ptr<PinnedHostBuffer> mapped_host_;
    std::vector<ObjectStorage> objects_;
    // Mutable because the join completes the statistics through the const interface that
    // const model objects expose.
    mutable MaterializationStats stats_;
    // Joins before the destination allocations above are destroyed.
    mutable std::unique_ptr<StreamTask> stream_task_;
};

MaterializedArtifact materialize(const Reader& reader, const MaterializationPlan& plan,
                                 DeviceContext& device, LoadProgress* progress = nullptr);

// Allocates tensor backing and read slots and reads the host resources before returning. Tensor
// addresses (not contents) and host resources are available immediately; finish_streaming() is
// required before reading tensor contents. The Reader and device must outlive the task, which
// joins on destruction. The progress callback is copied and invoked on the streaming thread.
MaterializedArtifact start_materialization(const Reader& reader, const MaterializationPlan& plan,
                                           DeviceContext& device,
                                           const LoadProgress* progress = nullptr);

} // namespace ninfer::artifact
