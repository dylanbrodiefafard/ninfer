#include "targets/qwen4/impl/runtime/resident_experts.h"

#include "targets/qwen4/impl/runtime/graph_memory.h"

#include "artifact/reader.h"

#include <algorithm>
#include <atomic>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

// Slot and table alignment: ops::moe_experts reads records at 256-byte aligned addresses.
constexpr std::size_t kSlotAlignment = 256;

std::size_t record_bytes(ops::MoeExpertCodec codec) {
    const auto bytes = static_cast<std::size_t>(expert_record_bytes(codec));
    if (bytes == 0 || bytes % kSlotAlignment != 0) {
        throw std::logic_error("ResidentExperts: a record is not a whole number of 256-byte units");
    }
    return bytes;
}

bool in_tail(std::span<const std::uint32_t> tail, std::size_t record) {
    return (tail[record / 32] >> (record % 32) & 1U) != 0;
}

void check_records(std::span<const ops::MoeExpertCodec> codecs, std::size_t tail_words) {
    if (codecs.empty() || codecs.size() % static_cast<std::size_t>(kMoeExperts) != 0 ||
        tail_words != codecs.size() / 32) {
        throw std::invalid_argument(
            "ResidentExperts: the records must be whole layers with one tail bit each");
    }
}

std::size_t table_bytes(std::int32_t layers) {
    if (layers < 1 || layers > kLayers) {
        throw std::invalid_argument("ResidentExperts: layers outside [1, kLayers]");
    }
    return static_cast<std::size_t>(layers) * static_cast<std::size_t>(kMoeExperts) *
           sizeof(std::uint64_t);
}

} // namespace

ResidentExpertPlan plan_resident_experts(std::span<const ops::MoeExpertCodec> codecs,
                                         std::span<const std::uint32_t> prior,
                                         std::size_t free_bytes,
                                         std::optional<std::size_t> requested_bytes) {
    if (prior.size() != codecs.size()) {
        throw std::invalid_argument("plan_resident_experts: the prior must rank every record");
    }
    ResidentExpertPlan plan{.tail = std::vector<std::uint32_t>(codecs.size() / 32, 0)};
    check_records(codecs, plan.tail.size());
    std::size_t total_bytes   = 0;
    std::size_t largest_bytes = 0;
    for (const ops::MoeExpertCodec codec : codecs) {
        total_bytes += record_bytes(codec);
        largest_bytes = std::max(largest_bytes, record_bytes(codec));
    }
    std::vector<std::size_t> coldest(codecs.size());
    std::iota(coldest.begin(), coldest.end(), std::size_t{0});
    std::ranges::stable_sort(coldest,
                             [&](std::size_t a, std::size_t b) { return prior[a] < prior[b]; });

    // The tail is a prefix of `coldest`. A longer tail only adds mapping bytes, so when the
    // resident bytes exceed the budget by `excess`, every tail shorter than the current one plus
    // ceil(excess / largest_bytes) records still exceeds it, and the loop skips straight past them.
    std::size_t tail_length = 0;
    for (;;) {
        std::size_t mapping_bytes = 0;
        if (tail_length != 0) {
            for (const std::size_t chunk :
                 ExpertHostStore::chunk_sizes(codecs, kExpertHostChunkBytes, plan.tail)) {
                mapping_bytes += host_registration_device_bytes(chunk);
            }
        }
        const std::size_t budget = fixed_expert_budget(free_bytes, requested_bytes, mapping_bytes);
        const std::size_t resident_bytes = total_bytes - plan.tail_bytes;
        if (resident_bytes <= budget) {
            plan.tail_records       = static_cast<std::int32_t>(tail_length);
            plan.resident_bytes     = resident_bytes;
            plan.tail_mapping_bytes = mapping_bytes;
            return plan;
        }
        const std::size_t step = (resident_bytes - budget + largest_bytes - 1) / largest_bytes;
        for (std::size_t added = 0; added < step && tail_length < coldest.size(); ++added) {
            const std::size_t record = coldest[tail_length++];
            plan.tail[record / 32] |= 1U << (record % 32);
            plan.tail_bytes += record_bytes(codecs[record]);
        }
    }
}

ResidentExperts::ResidentExperts(std::int32_t layers, cudaStream_t stream)
    : layers_(layers), stream_(stream), table_storage_(table_bytes(layers)),
      table_(table_storage_.p, DType::I64, {kMoeExperts, layers}) {
    CUDA_CHECK(cudaMemsetAsync(table_storage_.p, 0, table_storage_.bytes, stream_));
}

void ResidentExperts::place(const ExpertRecordSource& source, const ResidentExpertPlan& plan,
                            artifact::PinnedReadBuffers& staging, DeviceContext& device,
                            const artifact::LoadProgress* progress) {
    if (placed_) { throw std::logic_error("ResidentExperts: the records are already placed"); }
    const std::span<const ops::MoeExpertCodec> codecs = source.codecs();
    check_records(codecs, plan.tail.size());
    if (codecs.size() !=
        static_cast<std::size_t>(layers_) * static_cast<std::size_t>(kMoeExperts)) {
        throw std::invalid_argument("ResidentExperts: the source has another layer count");
    }

    // Resident records are packed layer-major; a tail record keeps no slot.
    constexpr std::size_t kNoSlot = ~std::size_t{0};
    std::vector<std::size_t> offsets(codecs.size(), kNoSlot);
    std::size_t resident_bytes = 0;
    std::int32_t tail_records  = 0;
    for (std::size_t record = 0; record < codecs.size(); ++record) {
        if (in_tail(plan.tail, record)) {
            ++tail_records;
            continue;
        }
        offsets[record] = resident_bytes;
        resident_bytes += record_bytes(codecs[record]);
    }
    if (resident_bytes != plan.resident_bytes || tail_records != plan.tail_records) {
        throw std::invalid_argument("ResidentExperts: the plan's byte or tail counts differ");
    }
    if (resident_bytes != 0) { resident_ = DeviceBuffer(resident_bytes); }
    if (tail_records != 0) {
        std::size_t total_bytes       = 0;
        std::size_t free_before_bytes = 0;
        std::size_t free_after_bytes  = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before_bytes, &total_bytes));
        tail_.emplace(codecs, kExpertHostChunkBytes, plan.tail);
        CUDA_CHECK(cudaMemGetInfo(&free_after_bytes, &total_bytes));
        check_host_registration("the routed-expert tail", tail_->kept_bytes(), free_before_bytes,
                                free_after_bytes, plan.tail_mapping_bytes);
    }

    // Chunks run concurrently on the reader's workers. A resident record is copied from the
    // chunk's read slot on the load stream, and the slot stays borrowed until the returned
    // completion has waited for those copies; a tail record is a host copy that finishes before
    // the call returns. Workers write distinct slots and tail records.
    // Non-null exactly when some offset is kNoSlot.
    ExpertHostStore* const tail = tail_.has_value() ? &*tail_ : nullptr;
    auto* const slots           = static_cast<std::byte*>(resident_.p);
    std::atomic<std::size_t> written{0};
    const auto deliver = [&](std::span<const ExpertRecordView> chunk,
                             std::size_t slot) -> artifact::Reader::Completion {
        device.bind_to_current_thread();
        bool copied = false;
        try {
            for (const ExpertRecordView& record : chunk) {
                const auto index = static_cast<std::size_t>(record.index);
                if (record.bytes.size() != record_bytes(codecs[index])) {
                    throw artifact::ArtifactError("routed record " + std::to_string(index) +
                                                  " has the wrong size");
                }
                if (offsets[index] == kNoSlot) {
                    tail->write_record(record.index / kMoeExperts, record.index % kMoeExperts,
                                       record.bytes);
                    continue;
                }
                CUDA_CHECK(cudaMemcpyAsync(slots + offsets[index], record.bytes.data(),
                                           record.bytes.size(), cudaMemcpyHostToDevice,
                                           device.load_stream));
                copied = true;
            }
            written.fetch_add(chunk.size(), std::memory_order_relaxed);
            return copied ? staging.release_after_copies(slot, device.load_stream)
                          : artifact::Reader::Completion{};
        } catch (...) {
            // The failing call's error wins; the load stream may still read the slot.
            if (copied) { static_cast<void>(cudaStreamSynchronize(device.load_stream)); }
            throw;
        }
    };
    source.stream(deliver, progress, staging.slots());
    CUDA_CHECK(cudaStreamSynchronize(device.load_stream));
    if (written.load() != codecs.size()) {
        throw artifact::ArtifactError("the routed-record pass delivered " +
                                      std::to_string(written.load()) + " of " +
                                      std::to_string(codecs.size()) + " records");
    }

    const std::span<const std::uint64_t> tail_addresses =
        tail != nullptr ? tail->device_addresses() : std::span<const std::uint64_t>{};
    std::vector<std::uint64_t> table(codecs.size());
    for (std::size_t record = 0; record < codecs.size(); ++record) {
        table[record] = offsets[record] == kNoSlot
                            ? tail_addresses[record]
                            : (reinterpret_cast<std::uint64_t>(slots + offsets[record]) |
                               static_cast<std::uint64_t>(codecs[record]));
    }
    CUDA_CHECK(cudaMemcpyAsync(table_.data, table.data(), table.size() * sizeof(std::uint64_t),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    codecs_.assign(codecs.begin(), codecs.end());
    tail_bits_    = plan.tail;
    tail_records_ = tail_records;
    placed_       = true;
}

void ResidentExperts::attribute_lookups(ExpertRouteProfile& profile) const {
    if (!placed_ || profile.decode_lookups.size() != codecs_.size()) {
        throw std::logic_error("ResidentExperts: attribution needs placed records and one count "
                               "per record");
    }
    profile.lookups    = {};
    profile.misses     = {};
    profile.miss_bytes = 0;
    for (std::size_t record = 0; record < codecs_.size(); ++record) {
        const std::uint64_t lookups = profile.decode_lookups[record];
        const auto codec            = static_cast<std::size_t>(codecs_[record]);
        profile.lookups[codec] += lookups;
        if (in_tail(tail_bits_, record)) {
            profile.misses[codec] += lookups;
            profile.miss_bytes += lookups * record_bytes(codecs_[record]);
        }
    }
}

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
