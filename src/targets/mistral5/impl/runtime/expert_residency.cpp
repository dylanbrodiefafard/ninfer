#include "targets/mistral5/impl/runtime/expert_residency.h"

#include "core/device.h"
#include "core/device_copy.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

constexpr std::size_t kStagePrefillMinTokens = 4096;
// The A16 wide prefill schedule groups up to 64 token routes into one expert job. Staging
// a record with more routes lets the later jobs reuse its VRAM copy.
constexpr std::int32_t kExpertRoutesPerJob = 64;

static_assert(ExpertResidency::kRecordBytes % artifact::Reader::direct_io_alignment == 0,
              "a record is whole direct-I/O blocks, so it is read straight into a host slot");

// The host pool's bytes; validates the slot counts first, since the pool is allocated before the
// constructor body runs.
std::size_t host_pool_bytes(std::int32_t vram_slots, std::int32_t host_slots) {
    if (vram_slots <= ExpertResidency::kSpareSlots || host_slots < ExpertResidency::kExperts) {
        throw std::invalid_argument(
            "expert residency: " + std::to_string(vram_slots) + " VRAM and " +
            std::to_string(host_slots) + " host slots; needs more than " +
            std::to_string(ExpertResidency::kSpareSlots) + " VRAM and at least " +
            std::to_string(ExpertResidency::kExperts) + " host");
    }
    return static_cast<std::size_t>(host_slots) * ExpertResidency::kRecordBytes;
}

template <std::size_t... I>
std::array<CudaEvent, sizeof...(I)> make_events(std::index_sequence<I...> /*unused*/) {
    return {(static_cast<void>(I), CudaEvent{cudaEventDisableTiming})...};
}

} // namespace

// --- SlotOrder ----------------------------------------------------------------------------------

ExpertResidency::SlotOrder::SlotOrder(std::int32_t slots)
    : prev_(static_cast<std::size_t>(slots), -1), next_(static_cast<std::size_t>(slots), -1),
      linked_(static_cast<std::size_t>(slots), false) {}

void ExpertResidency::SlotOrder::push_newest(std::int32_t slot) {
    const auto s = static_cast<std::size_t>(slot);
    prev_[s]     = newest_;
    next_[s]     = -1;
    if (newest_ >= 0) { next_[static_cast<std::size_t>(newest_)] = slot; }
    newest_ = slot;
    if (oldest_ < 0) { oldest_ = slot; }
    linked_[s] = true;
}

void ExpertResidency::SlotOrder::remove(std::int32_t slot) {
    const auto s = static_cast<std::size_t>(slot);
    if (!linked_[s]) { return; }
    if (prev_[s] >= 0) {
        next_[static_cast<std::size_t>(prev_[s])] = next_[s];
    } else {
        oldest_ = next_[s];
    }
    if (next_[s] >= 0) {
        prev_[static_cast<std::size_t>(next_[s])] = prev_[s];
    } else {
        newest_ = prev_[s];
    }
    prev_[s]   = -1;
    next_[s]   = -1;
    linked_[s] = false;
}

void ExpertResidency::SlotOrder::touch(std::int32_t slot) {
    if (slot == newest_) { return; }
    remove(slot);
    push_newest(slot);
}

template <class Skip>
std::int32_t ExpertResidency::SlotOrder::oldest(Skip&& skip) const {
    for (std::int32_t slot = oldest_; slot >= 0; slot = next_[static_cast<std::size_t>(slot)]) {
        if (!skip(slot)) { return slot; }
    }
    return -1;
}

// --- ExpertResidency ----------------------------------------------------------------------------

ExpertResidency::ExpertResidency(const ExpertRecordFile& file, std::int32_t vram_slots,
                                 std::int32_t host_slots, MtpExecution mtp,
                                 std::span<std::byte* const> copy_slots)
    : reader_(file.path), records_(file.range), vram_slots_(vram_slots), host_slots_(host_slots),
      host_records_(host_pool_bytes(vram_slots, host_slots), artifact::Reader::direct_io_alignment),
      location_(static_cast<std::size_t>(kRecords)),
      vram_owner_(static_cast<std::size_t>(vram_slots), -1),
      host_owner_(static_cast<std::size_t>(host_slots), -1),
      host_written_by_(static_cast<std::size_t>(host_slots), 0),
      vram_freed_by_(static_cast<std::size_t>(vram_slots), 0),
      copy_address_(copy_slots.begin(), copy_slots.end()), copy_owner_(copy_slots.size(), -1),
      copy_held_(copy_slots.size(), true),
      held_copy_slots_(static_cast<std::int32_t>(copy_slots.size())),
      vram_order_(vram_slots + static_cast<std::int32_t>(copy_slots.size())),
      host_order_(host_slots), operands_(2 * sizeof(std::int64_t) * kExperts),
      staging_(2 * sizeof(std::int64_t) * kExperts),
      eviction_events_(make_events(std::make_index_sequence<kEvictionEvents>{})),
      lookup_counts_(static_cast<std::size_t>(kRecords), 0) {
    if (records_.bytes != static_cast<std::uint64_t>(kRecords) * kRecordBytes) {
        throw std::invalid_argument("expert residency: the record range holds " +
                                    std::to_string(records_.bytes) + " bytes, not " +
                                    std::to_string(kRecords) + " records");
    }
    vram_records_ = DeviceBuffer(static_cast<std::size_t>(vram_slots) * kRecordBytes);

    // Records by class (the MTP layer first or last), then trunk records by descending
    // Geometry::expert_placement_prior count, ties in record order.
    const auto record_class = [mtp](std::int64_t record) {
        if (record / kExperts != Geometry::mtp_routed_layer) { return 1; }
        return mtp == MtpExecution::Enabled ? 0 : 2;
    };
    std::vector<std::int64_t> rank(static_cast<std::size_t>(kRecords));
    std::iota(rank.begin(), rank.end(), std::int64_t{0});
    std::stable_sort(rank.begin(), rank.end(), [&](std::int64_t a, std::int64_t b) {
        if (record_class(a) != record_class(b)) { return record_class(a) < record_class(b); }
        if (record_class(a) != 1) { return false; }
        return Geometry::expert_placement_prior[static_cast<std::size_t>(a)] >
               Geometry::expert_placement_prior[static_cast<std::size_t>(b)];
    });
    const std::int32_t placed_vram = vram_slots - kSpareSlots;
    const auto placed_host =
        static_cast<std::int32_t>(std::min<std::int64_t>(host_slots, kRecords - placed_vram));
    std::vector<std::int64_t> reads;
    std::vector<std::byte*> destinations;
    reads.reserve(static_cast<std::size_t>(placed_vram) + static_cast<std::size_t>(placed_host));
    destinations.reserve(reads.capacity());
    for (std::int32_t slot = 0; slot < placed_vram; ++slot) {
        const std::int64_t record                   = rank[static_cast<std::size_t>(slot)];
        location_[static_cast<std::size_t>(record)] = Location{Tier::Vram, slot};
        vram_owner_[static_cast<std::size_t>(slot)] = record;
        reads.push_back(record);
        destinations.push_back(vram_address(slot));
    }
    for (std::int32_t slot = 0; slot < placed_host; ++slot) {
        const std::int64_t record =
            rank[static_cast<std::size_t>(placed_vram) + static_cast<std::size_t>(slot)];
        location_[static_cast<std::size_t>(record)] = Location{Tier::Host, slot};
        host_owner_[static_cast<std::size_t>(slot)] = record;
        reads.push_back(record);
        destinations.push_back(host_address(slot));
    }
    // The MTP layer without the drafter ranks last and is never routed.
    const std::int64_t routable = kRecords - (mtp == MtpExecution::Enabled ? 0 : kExperts);
    copyable_records_           = std::max<std::int64_t>(0, routable - placed_vram);
    // The copy slots warm with the next ranks in the host pool, the hottest in the highest slot,
    // which the KV pool takes back last.
    const auto warmed = static_cast<std::int32_t>(std::min<std::int64_t>(
        {static_cast<std::int64_t>(copy_slots.size()), placed_host, copyable_records_}));
    const auto copies = static_cast<std::int32_t>(copy_slots.size());
    for (std::int32_t k = 0; k < warmed; ++k) {
        const std::int32_t copy = copies - 1 - k;
        const std::int64_t record =
            rank[static_cast<std::size_t>(placed_vram) + static_cast<std::size_t>(k)];
        location_[static_cast<std::size_t>(record)].copy = copy;
        copy_owner_[static_cast<std::size_t>(copy)]      = record;
    }
    for (std::int32_t copy = 0; copy < copies - warmed; ++copy) {
        free_copy_slots_.push_back(copy);
    }
    // The most frequent records start as the most recently used: copies, coldest first, then
    // the VRAM records.
    for (std::int32_t copy = copies - warmed; copy < copies; ++copy) {
        vram_order_.push_newest(vram_slots + copy);
    }
    for (std::int32_t slot = placed_vram - 1; slot >= 0; --slot) { vram_order_.push_newest(slot); }
    for (std::int32_t slot = placed_host - 1; slot >= 0; --slot) { host_order_.push_newest(slot); }
    for (std::int32_t slot = placed_vram; slot < vram_slots; ++slot) {
        spare_slots_.push_back(slot);
    }
    for (std::int32_t slot = host_slots - 1; slot >= placed_host; --slot) {
        free_host_slots_.push_back(slot);
    }
    read_records(reads, destinations);
    if (warmed > 0) {
        // The copy slots are KV pages whose startup writes (the State zeroing its storage) may
        // still be in flight on another stream.
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaStream_t promotion = promotion_stream_.get();
        for (std::int32_t copy = copies - warmed; copy < copies; ++copy) {
            const Location& where =
                location_[static_cast<std::size_t>(copy_owner_[static_cast<std::size_t>(copy)])];
            CUDA_CHECK(cudaMemcpyAsync(copy_address_[static_cast<std::size_t>(copy)],
                                       host_address(where.slot), kRecordBytes,
                                       cudaMemcpyHostToDevice, promotion));
        }
        CUDA_CHECK(cudaStreamSynchronize(promotion));
    }
}

ExpertResidency::~ExpertResidency() {
    // Copies on both streams read and write the slots this object owns.
    static_cast<void>(cudaStreamSynchronize(promotion_stream_.get()));
    static_cast<void>(cudaStreamSynchronize(eviction_stream_.get()));
}

void ExpertResidency::wait_for_eviction(cudaStream_t stream, std::uint64_t batch) const {
    if (batch == 0 || batch + kEvictionEvents <= eviction_batches_) { return; }
    CUDA_CHECK(cudaStreamWaitEvent(stream, eviction_events_[batch % kEvictionEvents].get(), 0));
}

void ExpertResidency::record_eviction_batch() {
    const std::uint64_t batch = ++eviction_batches_;
    cudaEvent_t event         = eviction_events_[batch % kEvictionEvents].get();
    // The event holds batch - kEvictionEvents, which wait_for_eviction treats as complete from
    // here on; it completes long before in steady state, so the host rarely waits.
    if (batch > kEvictionEvents) { CUDA_CHECK(cudaEventSynchronize(event)); }
    CUDA_CHECK(cudaEventRecord(event, eviction_stream_.get()));
}

std::byte* ExpertResidency::vram_address(std::int32_t slot) const {
    return static_cast<std::byte*>(vram_records_.p) + static_cast<std::size_t>(slot) * kRecordBytes;
}

std::byte* ExpertResidency::host_address(std::int32_t slot) const {
    return static_cast<std::byte*>(host_records_.data()) +
           static_cast<std::size_t>(slot) * kRecordBytes;
}

std::byte* ExpertResidency::entry_address(std::int32_t entry) const {
    return entry < vram_slots_ ? vram_address(entry)
                               : copy_address_[static_cast<std::size_t>(entry - vram_slots_)];
}

std::int64_t ExpertResidency::entry_owner(std::int32_t entry) const {
    return entry < vram_slots_ ? vram_owner_[static_cast<std::size_t>(entry)]
                               : copy_owner_[static_cast<std::size_t>(entry - vram_slots_)];
}

void ExpertResidency::drop_copy(std::int32_t copy) {
    std::int64_t& owner = copy_owner_[static_cast<std::size_t>(copy)];
    if (owner < 0) { return; }
    location_[static_cast<std::size_t>(owner)].copy = -1;
    owner                                           = -1;
    vram_order_.remove(vram_slots_ + copy);
}

void ExpertResidency::free_copy_slot(std::int32_t copy) {
    free_copy_slots_.insert(std::ranges::lower_bound(free_copy_slots_, copy), copy);
}

void ExpertResidency::check_copy_range(std::int32_t first, std::int32_t count) const {
    if (first < 0 || count < 0 || first > copy_slots() - count) {
        throw std::invalid_argument("expert residency: copy slots [" + std::to_string(first) +
                                    ", +" + std::to_string(count) + ") outside the " +
                                    std::to_string(copy_slots()) + " slots");
    }
}

void ExpertResidency::borrow_copy_slots(std::int32_t first, std::int32_t count,
                                        cudaStream_t stream) {
    check_copy_range(first, count);
    for (std::int32_t copy = first; copy < first + count; ++copy) {
        if (!copy_held_[static_cast<std::size_t>(copy)]) {
            throw std::invalid_argument("expert residency: copy slot " + std::to_string(copy) +
                                        " is already borrowed");
        }
    }
    for (std::int32_t copy = first; copy < first + count; ++copy) {
        drop_copy(copy);
        copy_held_[static_cast<std::size_t>(copy)] = false;
    }
    held_copy_slots_ -= count;
    std::erase_if(free_copy_slots_,
                  [&](std::int32_t copy) { return copy >= first && copy < first + count; });
    // promoted_ marks the latest promotion batch, and the promotion stream runs in order.
    CUDA_CHECK(cudaStreamWaitEvent(stream, promoted_.get(), 0));
}

void ExpertResidency::return_copy_slots(std::int32_t first, std::int32_t count) {
    check_copy_range(first, count);
    for (std::int32_t copy = first; copy < first + count; ++copy) {
        if (copy_held_[static_cast<std::size_t>(copy)]) {
            throw std::invalid_argument("expert residency: copy slot " + std::to_string(copy) +
                                        " is already held");
        }
    }
    for (std::int32_t copy = first; copy < first + count; ++copy) {
        copy_held_[static_cast<std::size_t>(copy)] = true;
        free_copy_slot(copy);
    }
    held_copy_slots_ += count;
}

template <class Routed>
ExpertResidency::Destination ExpertResidency::take_destination(Routed&& routed) {
    if (!free_copy_slots_.empty()) {
        const std::int32_t copy = free_copy_slots_.back();
        free_copy_slots_.pop_back();
        return Destination{.entry = vram_slots_ + copy, .victim = -1};
    }
    const std::int32_t oldest =
        vram_order_.oldest([&](std::int32_t entry) { return routed(entry_owner(entry)); });
    if (oldest < 0) { throw std::logic_error("expert residency: no VRAM record to replace"); }
    if (oldest >= vram_slots_) {
        drop_copy(oldest - vram_slots_);
        return Destination{.entry = oldest, .victim = -1};
    }
    if (spare_slots_.empty()) { return Destination{}; }
    const std::int32_t spare = spare_slots_.front();
    spare_slots_.pop_front();
    vram_order_.remove(oldest);
    return Destination{.entry = spare, .victim = oldest};
}

void ExpertResidency::read_records(std::span<const std::int64_t> records,
                                   std::span<std::byte* const> destinations) {
    std::vector<artifact::StreamRange> ranges;
    ranges.reserve(records.size());
    for (const std::int64_t record : records) {
        ranges.push_back(artifact::StreamRange{
            .range =
                artifact::FileRange{.offset = records_.offset +
                                              static_cast<std::uint64_t>(record) * kRecordBytes,
                                    .bytes  = kRecordBytes},
            .unit_bytes = kRecordBytes});
    }
    PinnedHostBuffer slot_storage(artifact::Reader::stream_slot_bytes *
                                      artifact::Reader::stream_slot_count,
                                  artifact::Reader::direct_io_alignment);
    std::vector<std::span<std::byte>> slots;
    slots.reserve(artifact::Reader::stream_slot_count);
    auto* const base = static_cast<std::byte*>(slot_storage.data());
    for (std::size_t i = 0; i < artifact::Reader::stream_slot_count; ++i) {
        slots.emplace_back(base + i * artifact::Reader::stream_slot_bytes,
                           artifact::Reader::stream_slot_bytes);
    }
    // A chunk holds whole records and each range is one record, so a chunk is one record. Each
    // worker copies on its own per-thread default stream (cudaMemcpyDefault: the destination is
    // device or pinned host memory) and waits for the copy before its slot is read again.
    const auto consume = [&](artifact::StreamChunk chunk, std::size_t) {
        CUDA_CHECK(cudaMemcpyAsync(destinations[chunk.range], chunk.payload.data.data(),
                                   chunk.payload.data.size(), cudaMemcpyDefault,
                                   cudaStreamPerThread));
        return artifact::Reader::Completion{
            [] { CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread)); }};
    };
    static_cast<void>(reader_.stream(ranges, slots, consume));
}

void ExpertResidency::load_from_file(std::int64_t record, std::span<const bool> routed_in_call,
                                     std::int32_t layer) {
    std::int32_t slot = -1;
    if (!free_host_slots_.empty()) {
        slot = free_host_slots_.back();
        free_host_slots_.pop_back();
    } else {
        slot = host_order_.oldest([&](std::int32_t candidate) {
            const std::int64_t owner = host_owner_[static_cast<std::size_t>(candidate)];
            return owner / kExperts == layer &&
                   routed_in_call[static_cast<std::size_t>(owner % kExperts)];
        });
        if (slot < 0) {
            throw std::logic_error("expert residency: no host slot to drop for a file read");
        }
        const std::int64_t dropped = host_owner_[static_cast<std::size_t>(slot)];
        // A copy never outlives its host record: the slot is free again.
        const std::int32_t copy = location_[static_cast<std::size_t>(dropped)].copy;
        if (copy >= 0) {
            drop_copy(copy);
            free_copy_slot(copy);
        }
        location_[static_cast<std::size_t>(dropped)] = Location{};
        host_order_.remove(slot);
    }
    // The slot may be the destination of an eviction still in flight.
    const std::uint64_t writer = host_written_by_[static_cast<std::size_t>(slot)];
    if (writer != 0 && writer + kEvictionEvents > eviction_batches_) {
        CUDA_CHECK(cudaEventSynchronize(eviction_events_[writer % kEvictionEvents].get()));
    }
    const auto started = std::chrono::steady_clock::now();
    const std::size_t read =
        reader_.read_direct(records_.offset + static_cast<std::uint64_t>(record) * kRecordBytes,
                            std::span(host_address(slot), kRecordBytes));
    if (read < kRecordBytes) {
        throw artifact::ArtifactError("short read of routed record " + std::to_string(record));
    }
    stats_.file_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    ++stats_.file_reads;
    host_owner_[static_cast<std::size_t>(slot)]      = record;
    host_written_by_[static_cast<std::size_t>(slot)] = 0;
    location_[static_cast<std::size_t>(record)]      = Location{Tier::Host, slot};
    host_order_.push_newest(slot);
}

PreparedExperts ExpertResidency::prepare(std::int32_t layer,
                                         std::span<const std::int32_t> expert_ids,
                                         ExpertTraffic traffic, cudaStream_t stream) {
    if (layer < 0 || layer >= Geometry::routed_layers) {
        throw std::invalid_argument("expert residency: routed layer " + std::to_string(layer) +
                                    " out of range");
    }
    const bool decode_width = traffic == ExpertTraffic::Decode;
    const bool stage_prefill =
        !decode_width && expert_ids.size() >= kStagePrefillMinTokens * Geometry::moe.top_k;
    std::array<bool, kExperts> routed{};
    std::array<std::int32_t, kExperts> route_counts{};
    for (const std::int32_t id : expert_ids) {
        if (id < 0 || id >= kExperts) {
            throw std::invalid_argument("expert residency: expert id " + std::to_string(id) +
                                        " outside [0, " + std::to_string(kExperts) + ")");
        }
        const auto expert = static_cast<std::size_t>(id);
        routed[expert]    = true;
        if (stage_prefill) { ++route_counts[expert]; }
    }
    auto* const table          = static_cast<std::int64_t*>(staging_.data());
    auto* const slots          = table + kExperts;
    ExpertLookupStats& lookups = decode_width ? stats_.decode : stats_.prefill;

    // A promotion copies host slot host_slot into recency-order entry `entry`; for a decode
    // promotion into a spare VRAM slot, `victim` names the VRAM slot whose record then moves into
    // that host slot.
    struct Promotion {
        std::int64_t record;
        std::int32_t host_slot;
        std::int32_t entry;
        std::int32_t victim;
    };

    std::array<Promotion, kSpareSlots> promotions{};
    std::int32_t promoted = 0;
    std::int32_t evicting = 0;
    // The latest eviction batches whose writes this call's mapped reads and promotions read.
    std::uint64_t mapped_after      = 0;
    std::uint64_t promotion_after   = 0;
    const std::int64_t first_record = std::int64_t{layer} * kExperts;
    const auto routed_record        = [&](std::int64_t record) {
        return record >= 0 && record / kExperts == layer &&
               routed[static_cast<std::size_t>(record % kExperts)];
    };
    std::array<std::int32_t, kExperts> order;
    if (stage_prefill) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return route_counts[static_cast<std::size_t>(a)] >
                   route_counts[static_cast<std::size_t>(b)];
        });
    }
    for (std::int32_t i = 0; i < kExperts; ++i) {
        const std::int32_t expert = stage_prefill ? order[static_cast<std::size_t>(i)] : i;
        const auto e              = static_cast<std::size_t>(expert);
        table[e]                  = 0;
        slots[e]                  = 0;
        if (!routed[e]) { continue; }
        const std::int64_t record = first_record + expert;
        if (decode_width) { ++lookup_counts_[static_cast<std::size_t>(record)]; }
        Location& where = location_[static_cast<std::size_t>(record)];
        if (where.tier == Tier::File) { load_from_file(record, routed, layer); }
        if (where.tier == Tier::Vram || where.copy >= 0) {
            const std::int32_t entry =
                where.tier == Tier::Vram ? where.slot : vram_slots_ + where.copy;
            table[e] =
                static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(entry_address(entry)));
            if (decode_width) { vram_order_.touch(entry); }
            ++(where.tier == Tier::Host ? lookups.copy_hits : lookups.vram_hits);
            continue;
        }
        table[e] =
            static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(host_address(where.slot)));
        if (decode_width) { host_order_.touch(where.slot); }
        const std::uint64_t writer = host_written_by_[static_cast<std::size_t>(where.slot)];
        Destination destination;
        if (decode_width) {
            if (promoted < kDecodePromotions) { destination = take_destination(routed_record); }
        } else if (stage_prefill && route_counts[e] > kExpertRoutesPerJob &&
                   static_cast<std::size_t>(promoted) < spare_slots_.size()) {
            // Prefill borrows a spare only for this pass's calls. The next prepare follows their
            // completion, so the slot is free again and the host record remains its durable copy.
            destination.entry = spare_slots_[static_cast<std::size_t>(promoted)];
        }
        if (destination.entry < 0) {
            mapped_after = std::max(mapped_after, writer);
            ++lookups.mapped_reads;
            continue;
        }
        const std::uint64_t freed =
            destination.entry < vram_slots_
                ? vram_freed_by_[static_cast<std::size_t>(destination.entry)]
                : 0;
        promotion_after = std::max({promotion_after, writer, freed});
        slots[e]        = static_cast<std::int64_t>(
            reinterpret_cast<std::uintptr_t>(entry_address(destination.entry)));
        promotions[static_cast<std::size_t>(promoted++)] = Promotion{.record    = record,
                                                                     .host_slot = where.slot,
                                                                     .entry     = destination.entry,
                                                                     .victim = destination.victim};
        if (destination.victim >= 0) {
            ++evicting;
            ++stats_.decode_evictions;
        }
        if (decode_width && destination.entry >= vram_slots_) {
            // A copy: the host record stays its durable copy.
            const std::int32_t copy                     = destination.entry - vram_slots_;
            copy_owner_[static_cast<std::size_t>(copy)] = record;
            where.copy                                  = copy;
            vram_order_.push_newest(destination.entry);
        }
        ++lookups.promotions;
    }

    PreparedExperts prepared;
    auto* const operands = static_cast<std::int64_t*>(operands_.p);
    prepared.table       = Tensor(operands, DType::I64, {kExperts});
    if (promoted > 0) {
        cudaStream_t promotion = promotion_stream_.get();
        wait_for_eviction(promotion, promotion_after);
        for (std::int32_t i = 0; i < promoted; ++i) {
            const Promotion& p = promotions[static_cast<std::size_t>(i)];
            CUDA_CHECK(cudaMemcpyAsync(entry_address(p.entry), host_address(p.host_slot),
                                       kRecordBytes, cudaMemcpyHostToDevice, promotion));
        }
        CUDA_CHECK(cudaEventRecord(promoted_.get(), promotion));
        if (evicting > 0) {
            cudaStream_t eviction = eviction_stream_.get();
            // Each promotion into a spare VRAM slot vacates its host slot; the victim
            // take_destination chose (the least recently used entry the call does not route)
            // moves into it once the promotions have read it, and its VRAM slot becomes a spare.
            // Waiting for promoted_ also orders every earlier promotion, so no victim is a
            // promotion still being written. Every earlier reader of the bank has completed
            // (prepare's precondition), so nothing reads a victim after the eviction frees it.
            CUDA_CHECK(cudaStreamWaitEvent(eviction, promoted_.get(), 0));
            const std::uint64_t batch = eviction_batches_ + 1;
            for (std::int32_t i = 0; i < promoted; ++i) {
                const Promotion& p = promotions[static_cast<std::size_t>(i)];
                if (p.victim < 0) { continue; }
                const std::int64_t evicted = vram_owner_[static_cast<std::size_t>(p.victim)];
                CUDA_CHECK(cudaMemcpyAsync(host_address(p.host_slot), vram_address(p.victim),
                                           kRecordBytes, cudaMemcpyDeviceToHost, eviction));
                vram_owner_[static_cast<std::size_t>(p.victim)]    = -1;
                vram_freed_by_[static_cast<std::size_t>(p.victim)] = batch;
                spare_slots_.push_back(p.victim);
                location_[static_cast<std::size_t>(evicted)] = Location{Tier::Host, p.host_slot};
                host_owner_[static_cast<std::size_t>(p.host_slot)]      = evicted;
                host_written_by_[static_cast<std::size_t>(p.host_slot)] = batch;
                vram_owner_[static_cast<std::size_t>(p.entry)]          = p.record;
                location_[static_cast<std::size_t>(p.record)] = Location{Tier::Vram, p.entry};
                vram_order_.push_newest(p.entry);
            }
            record_eviction_batch();
        }
        prepared.deferral = ops::MoeExpertsDeferral{
            .slots = Tensor(operands + kExperts, DType::I64, {kExperts}),
            .ready = promoted_.get(),
        };
        prepared.deferred = true;
    }
    wait_for_eviction(stream, mapped_after);
    // The table, and the deferral slots behind it when the call promotes.
    const std::size_t operand_bytes =
        sizeof(std::int64_t) * kExperts * (prepared.deferred ? std::size_t{2} : std::size_t{1});
    copy_device_rows_async(operands, operand_bytes, table, operand_bytes, operand_bytes, 1, stream);
    return prepared;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
