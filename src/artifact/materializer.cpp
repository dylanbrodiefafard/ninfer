#include "artifact/materializer.h"

#include "core/startup_phase.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace ninfer::artifact {
namespace {

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, const char* label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) { throw ArtifactError(label); }
    return a + b;
}

// One object payload copied out of a streamed file span, to the device arena or to the pinned
// mapped-host backing.
struct CopyRange {
    std::uint64_t source_begin = 0;
    std::uint64_t source_end   = 0;
    std::byte* destination     = nullptr;
    bool host                  = false;
};

struct StreamStats {
    std::uint64_t file_bytes;
    double upload_seconds;
};

StreamStats stream_tensors(const Reader& reader, const DeviceContext& device,
                           const LoadProgress& progress, PinnedReadBuffers& staging,
                           const std::vector<CopyRange>& ranges,
                           const std::vector<StreamRange>& spans,
                           const std::vector<std::size_t>& span_first, std::uint64_t total);

} // namespace

struct PinnedReadBuffers::EventDestroyer {
    void operator()(cudaEvent_t event) const noexcept { (void)cudaEventDestroy(event); }
};

PinnedReadBuffers::PinnedReadBuffers()
    : block_(Reader::stream_slot_count * Reader::stream_slot_bytes, Reader::direct_io_alignment) {
    slots_.reserve(Reader::stream_slot_count);
    events_.reserve(Reader::stream_slot_count);
    for (std::size_t i = 0; i < Reader::stream_slot_count; ++i) {
        slots_.emplace_back(static_cast<std::byte*>(block_.data()) + i * Reader::stream_slot_bytes,
                            Reader::stream_slot_bytes);
        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        events_.emplace_back(event);
    }
}

PinnedReadBuffers::~PinnedReadBuffers() = default;

std::span<std::byte> PinnedReadBuffers::block() const noexcept {
    return {static_cast<std::byte*>(block_.data()), block_.size()};
}

Reader::Completion PinnedReadBuffers::release_after_copies(std::size_t slot, cudaStream_t stream) {
    cudaEvent_t event = events_.at(slot).get();
    CUDA_CHECK(cudaEventRecord(event, stream));
    return [event] { CUDA_CHECK(cudaEventSynchronize(event)); };
}

struct MaterializedArtifact::StreamTask {
    PinnedReadBuffers staging;
    // Joins before staging is freed. Keeping the registration through the join also ensures
    // CUDA free-memory measurements during streaming see a fixed staging footprint.
    // Shared so that a failed join rethrows on every later wait instead of reporting success.
    std::shared_future<StreamStats> result;
};

MaterializedArtifact::MaterializedArtifact()                                = default;
MaterializedArtifact::~MaterializedArtifact()                               = default;
MaterializedArtifact::MaterializedArtifact(MaterializedArtifact&&) noexcept = default;

MaterializedArtifact& MaterializedArtifact::operator=(MaterializedArtifact&& other) noexcept {
    MaterializedArtifact incoming(std::move(other));
    device_arena_.swap(incoming.device_arena_);
    mapped_host_.swap(incoming.mapped_host_);
    objects_.swap(incoming.objects_);
    std::swap(stats_, incoming.stats_);
    stream_task_.swap(incoming.stream_task_);
    return *this;
}

void MaterializedArtifact::finish_streaming() const {
    if (!stream_task_) { return; }
    // The task stays until the join succeeds: after a failure the arena holds partial contents,
    // so every later call must rethrow the same error rather than report a completed load.
    const StreamStats& result = stream_task_->result.get();
    stats_.file_bytes =
        checked_add(stats_.file_bytes, result.file_bytes, "artifact read bytes overflow u64");
    stats_.upload_seconds = result.upload_seconds;
    stream_task_.reset();
}

bool MaterializedArtifact::poll_streaming() const {
    if (!stream_task_) { return false; }
    if (stream_task_->result.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return true;
    }
    finish_streaming();
    return false;
}

void* MaterializedArtifact::device_data(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].device == nullptr) {
        throw ArtifactError("object handle does not name a materialized tensor");
    }
    return objects_[handle.index].device;
}

std::span<const std::byte> MaterializedArtifact::resource_bytes(ObjectHandle handle) const {
    if (handle.index >= objects_.size() || objects_[handle.index].resource.empty()) {
        throw ArtifactError("object handle does not name a materialized resource");
    }
    return objects_[handle.index].resource;
}

std::vector<std::byte> MaterializedArtifact::take_resource_bytes(ObjectHandle handle) {
    if (handle.index >= objects_.size() || objects_[handle.index].resource.empty()) {
        throw ArtifactError("object handle does not name a materialized resource");
    }
    auto& resource = objects_[handle.index].resource;
    stats_.retained_resource_bytes -= resource.size();
    return std::move(resource);
}

DeviceArena& MaterializedArtifact::device_arena() {
    if (!device_arena_) { throw ArtifactError("artifact has no device tensor backing"); }
    return *device_arena_;
}

MaterializedArtifact MaterializedArtifact::prepare(const Reader& reader,
                                                   const MaterializationPlan& plan,
                                                   DeviceContext& device,
                                                   const LoadProgress* progress,
                                                   std::launch launch) {
    MaterializedArtifact out;
    out.objects_.resize(plan.object_count);
    const std::uint64_t capacity = plan.device_capacity_bytes;
    if (capacity == 0 || capacity > static_cast<std::uint64_t>(SIZE_MAX)) {
        throw ArtifactError("artifact tensor backing size is invalid");
    }
    out.device_arena_ = std::make_unique<DeviceArena>(static_cast<std::size_t>(capacity));
    out.stats_.device_capacity_bytes = capacity;
    out.stats_.tensor_count          = plan.device_objects.size() + plan.mapped_host_objects.size();
    out.stats_.resource_count        = plan.host_objects.size();

    std::vector<CopyRange> ranges;
    ranges.reserve(plan.device_objects.size() + plan.mapped_host_objects.size());
    std::uint64_t total = 0;
    if (plan.mapped_host_capacity_bytes != 0) {
        if (plan.mapped_host_capacity_bytes > static_cast<std::uint64_t>(SIZE_MAX)) {
            throw ArtifactError("artifact mapped host backing size is invalid");
        }
        out.mapped_host_ = std::make_unique<PinnedHostBuffer>(
            static_cast<std::size_t>(plan.mapped_host_capacity_bytes), 4096);
        auto* base = static_cast<std::byte*>(out.mapped_host_->data());
        for (const DeviceMaterialization& placement : plan.mapped_host_objects) {
            const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
            if (payload.data.size() != placement.bytes ||
                placement.offset > out.mapped_host_->size() - placement.bytes ||
                placement.offset % placement.alignment != 0) {
                throw ArtifactError(
                    "mapped host materialization plan does not match artifact payload");
            }
            // Pinned host memory is device-addressable at the same pointer under unified
            // addressing.
            out.objects_.at(placement.object.index).device = base + placement.offset;
            out.stats_.mapped_host_bytes += placement.bytes;
            ranges.push_back(CopyRange{
                .source_begin = payload.absolute_offset,
                .source_end   = checked_add(payload.absolute_offset, placement.bytes,
                                            "artifact tensor source range overflows u64"),
                .destination  = base + placement.offset,
                .host         = true,
            });
            total = checked_add(total, placement.bytes, "artifact tensor byte count overflows u64");
        }
    }

    for (const HostMaterialization& placement : plan.host_objects) {
        auto& resource            = out.objects_.at(placement.object.index).resource;
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        resource.resize(payload.data.size());
        out.stats_.file_bytes =
            checked_add(out.stats_.file_bytes, reader.read_bytes(payload.absolute_offset, resource),
                        "artifact read bytes overflow u64");
        out.stats_.retained_resource_bytes += resource.size();
    }

    for (const DeviceMaterialization& placement : plan.device_objects) {
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        DeviceSpan storage =
            out.device_arena_->alloc_bytes(static_cast<std::size_t>(placement.bytes),
                                           static_cast<std::size_t>(placement.alignment));
        const auto actual_offset =
            static_cast<std::uint64_t>(static_cast<std::byte*>(storage.data) -
                                       static_cast<std::byte*>(out.device_arena_->base()));
        if (actual_offset != placement.offset || payload.data.size() != placement.bytes) {
            throw ArtifactError("materialization plan does not match artifact payload");
        }
        out.objects_.at(placement.object.index).device = storage.data;
        ranges.push_back(CopyRange{
            .source_begin = payload.absolute_offset,
            .source_end   = checked_add(payload.absolute_offset, placement.bytes,
                                        "artifact tensor source range overflows u64"),
            .destination  = static_cast<std::byte*>(storage.data),
        });
        total = checked_add(total, placement.bytes, "artifact tensor byte count overflows u64");
    }
    if (plan.device_objects.empty()) {
        throw ArtifactError("materialization plan has no device tensors");
    }
    std::sort(ranges.begin(), ranges.end(), [](const CopyRange& a, const CopyRange& b) {
        return a.source_begin < b.source_begin;
    });
    for (std::size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].source_begin < ranges[i - 1].source_end) {
            throw ArtifactError("materialization source ranges overlap");
        }
    }

    // Ranges closer than one direct-I/O block share a streamed span; larger gaps are skipped.
    // spans[k] covers ranges[span_first[k], span_first[k + 1]).
    std::vector<StreamRange> spans;
    std::vector<std::size_t> span_first;
    for (std::size_t first = 0; first < ranges.size();) {
        std::size_t last = first + 1;
        while (last < ranges.size() && ranges[last].source_begin - ranges[last - 1].source_end <
                                           Reader::direct_io_alignment) {
            ++last;
        }
        spans.push_back({.range = {ranges[first].source_begin,
                                   ranges[last - 1].source_end - ranges[first].source_begin}});
        span_first.push_back(first);
        first = last;
    }
    span_first.push_back(ranges.size());

    auto task                     = std::make_unique<StreamTask>();
    out.stats_.peak_staging_bytes = task->staging.block().size();
    out.stats_.h2d_bytes          = total - out.stats_.mapped_host_bytes;
    task->result =
        std::async(launch, [&reader, &device, &staging = task->staging, ranges = std::move(ranges),
                            spans = std::move(spans), span_first = std::move(span_first), total,
                            launch, report = progress == nullptr ? LoadProgress{} : *progress] {
            const auto stream = [&] {
                return stream_tensors(reader, device, report, staging, ranges, spans, span_first,
                                      total);
            };
            if (launch == std::launch::async) {
                device.bind_to_current_thread();
                return timed_startup_phase("dense-weights-stream", stream);
            }
            return stream();
        }).share();
    out.stream_task_ = std::move(task);
    return out;
}

namespace {

StreamStats stream_tensors(const Reader& reader, const DeviceContext& device,
                           const LoadProgress& progress, PinnedReadBuffers& staging,
                           const std::vector<CopyRange>& ranges,
                           const std::vector<StreamRange>& spans,
                           const std::vector<std::size_t>& span_first, std::uint64_t total) {
    std::atomic<std::uint64_t> copied{0};
    std::uint64_t last_published = 0;
    const auto start             = std::chrono::steady_clock::now();
    if (progress.callback) { progress.callback("weights", 0, total); }
    // Runs on the reader's workers, concurrently and in no particular chunk order.
    const auto consume = [&](StreamChunk chunk, std::size_t slot) -> Reader::Completion {
        device.bind_to_current_thread();
        const auto chunk_begin = chunk.payload.absolute_offset;
        const auto chunk_end   = chunk_begin + chunk.payload.data.size();
        const auto first = ranges.begin() + static_cast<std::ptrdiff_t>(span_first[chunk.range]);
        const auto last = ranges.begin() + static_cast<std::ptrdiff_t>(span_first[chunk.range + 1]);
        bool device_copies = false;
        try {
            std::uint64_t amount_copied = 0;
            for (auto range = std::upper_bound(first, last, chunk_begin,
                                               [](std::uint64_t offset, const CopyRange& r) {
                                                   return offset < r.source_end;
                                               });
                 range != last && range->source_begin < chunk_end; ++range) {
                const auto begin  = std::max(chunk_begin, range->source_begin);
                const auto end    = std::min(chunk_end, range->source_end);
                const auto amount = static_cast<std::size_t>(end - begin);
                std::byte* destination =
                    range->destination + static_cast<std::size_t>(begin - range->source_begin);
                const std::byte* source =
                    chunk.payload.data.data() + static_cast<std::size_t>(begin - chunk_begin);
                if (range->host) {
                    std::memcpy(destination, source, amount);
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(destination, source, amount, cudaMemcpyHostToDevice,
                                               device.load_stream));
                    device_copies = true;
                }
                amount_copied += amount;
            }
            copied.fetch_add(amount_copied, std::memory_order_relaxed);
            return device_copies ? staging.release_after_copies(slot, device.load_stream)
                                 : Reader::Completion{};
        } catch (...) {
            // A consumer that throws has no completion: it must settle its own copies.
            (void)cudaStreamSynchronize(device.load_stream);
            throw;
        }
    };
    const auto heartbeat = [&] {
        const std::uint64_t now = copied.load(std::memory_order_relaxed);
        if (progress.callback && now != last_published && now < total) {
            last_published = now;
            progress.callback("weights", now, total);
        }
    };
    const auto file_bytes = reader.stream(spans, staging.slots(), consume, heartbeat);
    CUDA_CHECK(cudaStreamSynchronize(device.load_stream));
    if (copied.load() != total) {
        throw ArtifactError("direct materialization did not cover every tensor byte");
    }
    const auto seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (progress.callback) { progress.callback("weights", total, total); }
    return {.file_bytes = file_bytes, .upload_seconds = seconds};
}

} // namespace

MaterializedArtifact materialize(const Reader& reader, const MaterializationPlan& plan,
                                 DeviceContext& device, LoadProgress* progress) {
    auto out = MaterializedArtifact::prepare(reader, plan, device, progress, std::launch::deferred);
    out.finish_streaming();
    return out;
}

MaterializedArtifact start_materialization(const Reader& reader, const MaterializationPlan& plan,
                                           DeviceContext& device, const LoadProgress* progress) {
    return MaterializedArtifact::prepare(reader, plan, device, progress, std::launch::async);
}

} // namespace ninfer::artifact
