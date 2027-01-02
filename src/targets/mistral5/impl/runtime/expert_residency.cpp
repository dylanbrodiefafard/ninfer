#include "targets/mistral5/impl/runtime/expert_residency.h"

#include "core/device.h"
#include "core/device_copy.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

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

// The score of an empty cache entry, which no scan selects.
constexpr float kEmptyScore = std::numeric_limits<float>::infinity();

} // namespace

ExpertResidency::ExpertResidency(const ExpertRecordFile& file, std::int32_t vram_slots,
                                 std::int32_t host_slots, MtpExecution mtp,
                                 std::span<std::byte* const> kv_slots,
                                 std::span<std::byte* const> scratch_slots)
    : reader_(file.path), records_(file.range), vram_slots_(vram_slots), host_slots_(host_slots),
      host_records_(host_pool_bytes(vram_slots, host_slots), artifact::Reader::direct_io_alignment),
      location_(static_cast<std::size_t>(kRecords)),
      entry_owner_(static_cast<std::size_t>(vram_slots) + kv_slots.size() +
                       static_cast<std::size_t>(kStagingSlots) + scratch_slots.size(),
                   -1),
      host_owner_(static_cast<std::size_t>(host_slots), -1),
      recent_uses_(static_cast<std::size_t>(kRecords), 0.0F),
      steady_uses_(static_cast<std::size_t>(kRecords), 0.0F),
      use_score_(static_cast<std::size_t>(kRecords), 0.0F),
      entry_score_(entry_owner_.size(), kEmptyScore), entry_exclusive_(entry_owner_.size(), 0.0F),
      host_written_by_(static_cast<std::size_t>(host_slots), 0),
      vram_freed_by_(static_cast<std::size_t>(vram_slots), 0),
      first_staging_slot_(static_cast<std::int32_t>(kv_slots.size())),
      operands_(2 * sizeof(std::int64_t) * kExperts), staging_(2 * sizeof(std::int64_t) * kExperts),
      eviction_events_(make_events(std::make_index_sequence<kEvictionEvents>{})),
      lookup_counts_(static_cast<std::size_t>(kRecords), 0) {
    if (records_.bytes != static_cast<std::uint64_t>(kRecords) * kRecordBytes) {
        throw std::invalid_argument("expert residency: the record range holds " +
                                    std::to_string(records_.bytes) + " bytes, not " +
                                    std::to_string(kRecords) + " records");
    }
    vram_records_ =
        DeviceBuffer(static_cast<std::size_t>(vram_slots + kStagingSlots) * kRecordBytes);
    copy_address_.assign(kv_slots.begin(), kv_slots.end());
    for (std::int32_t k = 0; k < kStagingSlots; ++k) {
        copy_address_.push_back(vram_address(vram_slots + k));
    }
    copy_address_.insert(copy_address_.end(), scratch_slots.begin(), scratch_slots.end());
    copy_held_.assign(copy_address_.size(), true);
    held_copy_slots_ = copy_slots();
    movers_.reserve(copy_address_.size());
    moved_records_.reserve(copy_address_.size());
    places_.reserve(entry_owner_.size());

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
    // A record starts with one use at the highest prior count, scaled by its own count, so the
    // prior orders the first replacements and fades with the first rounds.
    const auto highest_prior = static_cast<float>(
        std::max<std::uint32_t>(1, *std::ranges::max_element(Geometry::expert_placement_prior)));
    for (std::int64_t record = 0; record < kRecords; ++record) {
        const auto r = static_cast<std::size_t>(record);
        switch (record_class(record)) {
        case 0:
            recent_uses_[r] = 1.0F;
            break;
        case 1:
            recent_uses_[r] =
                static_cast<float>(Geometry::expert_placement_prior[r]) / highest_prior;
            break;
        default:
            break;
        }
        steady_uses_[r] = recent_uses_[r];
        use_score_[r]   = (1.0F + kSteadyWeight) * recent_uses_[r];
    }

    const std::int32_t placed_vram = vram_slots - kSpareSlots;
    const auto placed_host =
        static_cast<std::int32_t>(std::min<std::int64_t>(host_slots, kRecords - placed_vram));
    std::vector<std::int64_t> reads;
    std::vector<std::byte*> destinations;
    reads.reserve(static_cast<std::size_t>(placed_vram) + static_cast<std::size_t>(host_slots));
    destinations.reserve(reads.capacity());
    for (std::int32_t slot = 0; slot < placed_host; ++slot) {
        const std::int64_t record =
            rank[static_cast<std::size_t>(placed_vram) + static_cast<std::size_t>(slot)];
        hold_host_slot(record, slot);
        reads.push_back(record);
        destinations.push_back(host_address(slot));
    }
    // The surplus host slots go to the lowest-ranked VRAM records, which are filled from there.
    const std::int32_t clean_vram = std::min(host_slots - placed_host, placed_vram);
    for (std::int32_t k = 0; k < clean_vram; ++k) {
        const std::int64_t record = rank[static_cast<std::size_t>(placed_vram - 1 - k)];
        hold_host_slot(record, placed_host + k);
        reads.push_back(record);
        destinations.push_back(host_address(placed_host + k));
    }
    for (std::int32_t slot = host_slots - 1; slot >= placed_host + clean_vram; --slot) {
        free_host_slots_.push_back(slot);
    }
    std::vector<std::int32_t> filled_from_host;
    for (std::int32_t slot = 0; slot < placed_vram; ++slot) {
        const std::int64_t record = rank[static_cast<std::size_t>(slot)];
        fill_entry(slot, record);
        if (slot >= placed_vram - clean_vram) {
            filled_from_host.push_back(slot);
            continue;
        }
        reads.push_back(record);
        destinations.push_back(vram_address(slot));
    }
    for (std::int32_t slot = placed_vram; slot < vram_slots; ++slot) {
        spare_slots_.push_back(slot);
    }
    // The MTP layer without the drafter ranks last and is never routed.
    const std::int64_t routable = kRecords - (mtp == MtpExecution::Enabled ? 0 : kExperts);
    copyable_records_           = std::max<std::int64_t>(0, routable - placed_vram);
    // The copy slots warm with the next ranks in the host pool, the hottest in the highest slot,
    // which each lender takes back last.
    const std::int32_t copies = copy_slots();
    const auto warmed =
        static_cast<std::int32_t>(std::min<std::int64_t>({copies, placed_host, copyable_records_}));
    for (std::int32_t k = 0; k < warmed; ++k) {
        const std::int32_t entry = vram_slots + copies - 1 - k;
        fill_entry(entry,
                   rank[static_cast<std::size_t>(placed_vram) + static_cast<std::size_t>(k)]);
        filled_from_host.push_back(entry);
    }
    for (std::int32_t copy = 0; copy < copies - warmed; ++copy) {
        free_copy_slots_.push_back(copy);
    }
    read_records(reads, destinations);
    if (!filled_from_host.empty()) {
        // The lenders' startup writes (the State zeroing its storage) may still be in flight on
        // another stream.
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaStream_t promotion = promotion_stream_.get();
        for (const std::int32_t entry : filled_from_host) {
            const Location& where =
                location_[static_cast<std::size_t>(entry_owner_[static_cast<std::size_t>(entry)])];
            CUDA_CHECK(cudaMemcpyAsync(entry_address(entry), host_address(where.host), kRecordBytes,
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

void ExpertResidency::fill_entry(std::int32_t entry, std::int64_t record) {
    const auto e        = static_cast<std::size_t>(entry);
    Location& where     = location_[static_cast<std::size_t>(record)];
    entry_owner_[e]     = record;
    entry_score_[e]     = use_score_[static_cast<std::size_t>(record)];
    entry_exclusive_[e] = where.host < 0 ? 1.0F : 0.0F;
    where.entry         = entry;
}

std::int64_t ExpertResidency::empty_entry(std::int32_t entry) {
    const auto e              = static_cast<std::size_t>(entry);
    const std::int64_t record = entry_owner_[e];
    entry_owner_[e]           = -1;
    entry_score_[e]           = kEmptyScore;
    entry_exclusive_[e]       = 0.0F;
    if (record >= 0) { location_[static_cast<std::size_t>(record)].entry = -1; }
    return record;
}

void ExpertResidency::hold_host_slot(std::int64_t record, std::int32_t host) {
    Location& where                             = location_[static_cast<std::size_t>(record)];
    where.host                                  = host;
    host_owner_[static_cast<std::size_t>(host)] = record;
    if (where.entry >= 0) { entry_exclusive_[static_cast<std::size_t>(where.entry)] = 0.0F; }
}

std::int32_t ExpertResidency::release_host_slot(std::int64_t record) {
    Location& where                             = location_[static_cast<std::size_t>(record)];
    const std::int32_t host                     = std::exchange(where.host, -1);
    host_owner_[static_cast<std::size_t>(host)] = -1;
    if (where.entry >= 0) { entry_exclusive_[static_cast<std::size_t>(where.entry)] = 1.0F; }
    return host;
}

void ExpertResidency::age_use_scores() {
    // Rounding would keep an unused record's counts at a subnormal value, slow to multiply, for
    // ever.
    const auto decayed = [](float uses, float decay) {
        constexpr float kLeastUses = 1e-30F;
        return uses < kLeastUses ? 0.0F : uses * decay;
    };
    static const float recent_decay = std::exp2(-1.0F / kRecentHalfLife);
    static const float steady_decay = std::exp2(-1.0F / kSteadyHalfLife);
    for (std::size_t r = 0; r < use_score_.size(); ++r) {
        recent_uses_[r] = decayed(recent_uses_[r], recent_decay);
        steady_uses_[r] = decayed(steady_uses_[r], steady_decay);
        use_score_[r]   = recent_uses_[r] + kSteadyWeight * steady_uses_[r];
    }
    for (std::size_t e = 0; e < entry_score_.size(); ++e) {
        if (entry_owner_[e] >= 0) {
            entry_score_[e] = use_score_[static_cast<std::size_t>(entry_owner_[e])];
        }
    }
}

void ExpertResidency::count_use(std::int64_t record) {
    const auto r = static_cast<std::size_t>(record);
    recent_uses_[r] += 1.0F;
    steady_uses_[r] += 1.0F;
    use_score_[r] += 1.0F + kSteadyWeight;
    const std::int32_t entry = location_[r].entry;
    if (entry >= 0) { entry_score_[static_cast<std::size_t>(entry)] = use_score_[r]; }
}

template <class Routed>
std::size_t ExpertResidency::find_victims(std::span<Victim> victims, Routed&& routed) const {
    if (victims.empty()) { return 0; }
    std::size_t found = 0;
    float limit       = kEmptyScore; // the cost a further victim must stay below
    for (std::size_t e = 0; e < entry_score_.size(); ++e) {
        const float cost = entry_score_[e] + entry_exclusive_[e] * kExclusiveUses;
        if (cost >= limit || routed(entry_owner_[e])) { continue; }
        std::size_t at = found < victims.size() ? found++ : found - 1;
        for (; at > 0 && victims[at - 1].cost > cost; --at) { victims[at] = victims[at - 1]; }
        victims[at] = Victim{.cost = cost, .entry = static_cast<std::int32_t>(e)};
        if (found == victims.size()) { limit = victims[found - 1].cost; }
    }
    return found;
}

template <class Routed>
std::int32_t ExpertResidency::most_used_clean_entry(Routed&& routed) const {
    std::int32_t best = -1;
    float highest     = -1.0F;
    for (std::size_t e = 0; e < entry_score_.size(); ++e) {
        if (entry_score_[e] <= highest || entry_exclusive_[e] != 0.0F || entry_owner_[e] < 0 ||
            routed(entry_owner_[e])) {
            continue;
        }
        highest = entry_score_[e];
        best    = static_cast<std::int32_t>(e);
    }
    return best;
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
    held_copy_slots_ -= count;
    std::erase_if(free_copy_slots_,
                  [&](std::int32_t copy) { return copy >= first && copy < first + count; });
    movers_.clear();
    for (std::int32_t copy = first; copy < first + count; ++copy) {
        copy_held_[static_cast<std::size_t>(copy)] = false;
        const std::int32_t entry                   = vram_slots_ + copy;
        if (entry_owner_[static_cast<std::size_t>(entry)] >= 0) {
            movers_.push_back(
                {.score = entry_score_[static_cast<std::size_t>(entry)], .entry = entry});
        }
    }
    rehouse_movers(stream);
    // promoted_ marks the latest promotion batch, and the promotion stream runs in order.
    CUDA_CHECK(cudaStreamWaitEvent(stream, promoted_.get(), 0));
}

void ExpertResidency::rehouse_movers(cudaStream_t stream) {
    std::ranges::sort(movers_, std::ranges::greater{}, &ScoredEntry::score);
    moved_records_.clear();
    for (const ScoredEntry& mover : movers_) { moved_records_.push_back(empty_entry(mover.entry)); }
    // Free slots first, then the clean records by ascending use. An empty entry scores infinity.
    places_.clear();
    for (const std::int32_t copy : free_copy_slots_) {
        places_.push_back({.score = -1.0F, .entry = vram_slots_ + copy});
    }
    for (std::size_t e = 0; e < entry_score_.size(); ++e) {
        if (entry_exclusive_[e] == 0.0F && entry_score_[e] != kEmptyScore) {
            places_.push_back({.score = entry_score_[e], .entry = static_cast<std::int32_t>(e)});
        }
    }
    const std::size_t candidates = std::min(movers_.size(), places_.size());
    std::ranges::partial_sort(places_, places_.begin() + static_cast<std::ptrdiff_t>(candidates),
                              std::ranges::less{}, &ScoredEntry::score);
    std::size_t moves = 0;
    while (moves < candidates && places_[moves].score < movers_[moves].score) { ++moves; }
    if (moves == 0) { return; }
    cudaStream_t promotion = promotion_stream_.get();
    CUDA_CHECK(cudaEventRecord(readers_done_.get(), stream));
    CUDA_CHECK(cudaStreamWaitEvent(promotion, readers_done_.get(), 0));
    for (std::size_t i = 0; i < moves; ++i) {
        const std::int32_t place = places_[i].entry;
        if (entry_owner_[static_cast<std::size_t>(place)] >= 0) {
            static_cast<void>(empty_entry(place));
        } else {
            std::erase(free_copy_slots_, place - vram_slots_);
        }
        fill_entry(place, moved_records_[i]);
        CUDA_CHECK(cudaMemcpyAsync(entry_address(place), entry_address(movers_[i].entry),
                                   kRecordBytes, cudaMemcpyDeviceToDevice, promotion));
    }
    CUDA_CHECK(cudaEventRecord(promoted_.get(), promotion));
}

void ExpertResidency::begin_prefill(std::int32_t scratch_slots, cudaStream_t stream) {
    if (scratch_slots < 0 || scratch_slots > copy_slots() - first_staging_slot_ - kStagingSlots) {
        throw std::invalid_argument("expert residency: a prefill call takes " +
                                    std::to_string(scratch_slots) + " scratch slots");
    }
    const std::int32_t wanted = kStagingSlots + scratch_slots;
    if (wanted > prefill_slots_) {
        borrow_copy_slots(first_staging_slot_ + prefill_slots_, wanted - prefill_slots_, stream);
    } else {
        return_copy_slots(first_staging_slot_ + wanted, prefill_slots_ - wanted);
    }
    prefill_slots_ = wanted;
}

void ExpertResidency::begin_round() {
    return_copy_slots(first_staging_slot_, prefill_slots_);
    prefill_slots_ = 0;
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
        float lowest = kEmptyScore;
        for (std::int32_t candidate = 0; candidate < host_slots_; ++candidate) {
            const std::int64_t owner = host_owner_[static_cast<std::size_t>(candidate)];
            const float score        = use_score_[static_cast<std::size_t>(owner)];
            if (score >= lowest || (owner / kExperts == layer &&
                                    routed_in_call[static_cast<std::size_t>(owner % kExperts)])) {
                continue;
            }
            lowest = score;
            slot   = candidate;
        }
        if (slot < 0) {
            throw std::logic_error("expert residency: no host slot to drop for a file read");
        }
        const std::int64_t dropped = host_owner_[static_cast<std::size_t>(slot)];
        const std::int32_t entry   = location_[static_cast<std::size_t>(dropped)].entry;
        if (is_copy_slot(entry)) {
            // A copy slot holds only clean records.
            static_cast<void>(empty_entry(entry));
            free_copy_slot(entry - vram_slots_);
        }
        static_cast<void>(release_host_slot(dropped));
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
    host_written_by_[static_cast<std::size_t>(slot)] = 0;
    hold_host_slot(record, slot);
}

PreparedExperts ExpertResidency::prepare(std::int32_t layer,
                                         std::span<const std::int32_t> expert_ids,
                                         ExpertTraffic traffic, cudaStream_t stream,
                                         cudaStream_t side_stream) {
    if (layer < 0 || layer >= Geometry::routed_layers) {
        throw std::invalid_argument("expert residency: routed layer " + std::to_string(layer) +
                                    " out of range");
    }
    const bool decode_width = traffic == ExpertTraffic::Decode;
    if (decode_width != (prefill_slots_ == 0)) {
        throw std::logic_error("expert residency: a call of traffic it was not started for");
    }
    std::array<bool, kExperts> routed{};
    std::array<std::int32_t, kExperts> route_counts{};
    for (const std::int32_t id : expert_ids) {
        if (id < 0 || id >= kExperts) {
            throw std::invalid_argument("expert residency: expert id " + std::to_string(id) +
                                        " outside [0, " + std::to_string(kExperts) + ")");
        }
        const auto expert = static_cast<std::size_t>(id);
        routed[expert]    = true;
        ++route_counts[expert];
    }
    auto* const table          = static_cast<std::int64_t*>(staging_.data());
    auto* const slots          = table + kExperts;
    ExpertLookupStats& lookups = decode_width ? stats_.decode : stats_.prefill;

    // A promotion copies host slot `host` into cache entry `entry`. Before it, `move_from` names a
    // copy slot whose record moves to VRAM slot `move_to`, or is -1; after it, `evict_from` names
    // a VRAM slot whose record moves to host slot `evict_to`, or is -1.
    struct Promotion {
        std::int32_t host       = -1;
        std::int32_t entry      = -1;
        std::int32_t move_from  = -1;
        std::int32_t move_to    = -1;
        std::int32_t evict_from = -1;
        std::int32_t evict_to   = -1;
    };

    std::array<Promotion, kSpareSlots + kStagingSlots> promotions{};
    std::size_t promoted = 0;
    std::size_t evicting = 0;
    // The latest eviction batches whose writes this call's mapped reads and promotions read.
    std::uint64_t mapped_after      = 0;
    std::uint64_t promotion_after   = 0;
    const std::int64_t first_record = std::int64_t{layer} * kExperts;
    const auto routed_record        = [&](std::int64_t record) {
        return record >= 0 && record / kExperts == layer &&
               routed[static_cast<std::size_t>(record % kExperts)];
    };
    const auto device_word = [](const std::byte* address) {
        return static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(address));
    };
    // The routed experts that only the host pool holds, in promotion or staging order.
    std::array<std::int32_t, kExperts> uncached;
    std::size_t uncached_count = 0;
    if (decode_width && layer == 0) { age_use_scores(); }
    for (std::int32_t expert = 0; expert < kExperts; ++expert) {
        const auto e = static_cast<std::size_t>(expert);
        table[e]     = 0;
        slots[e]     = 0;
        if (!routed[e]) { continue; }
        const std::int64_t record = first_record + expert;
        if (decode_width) {
            ++lookup_counts_[static_cast<std::size_t>(record)];
            count_use(record);
        }
        const Location& where = location_[static_cast<std::size_t>(record)];
        if (where.entry < 0 && where.host < 0) { load_from_file(record, routed, layer); }
        if (where.entry >= 0) {
            table[e] = device_word(entry_address(where.entry));
            ++(is_copy_slot(where.entry) ? lookups.copy_hits : lookups.vram_hits);
            continue;
        }
        table[e]                   = device_word(host_address(where.host));
        uncached[uncached_count++] = expert;
    }
    if (!decode_width) {
        std::sort(uncached.begin(), uncached.begin() + static_cast<std::ptrdiff_t>(uncached_count),
                  [&](std::int32_t a, std::int32_t b) {
                      return route_counts[static_cast<std::size_t>(a)] >
                             route_counts[static_cast<std::size_t>(b)];
                  });
    }

    // Copies `expert`'s record into `entry` before the call's routed experts run.
    const auto promote = [&](std::int32_t expert, std::int32_t entry, Promotion promotion) {
        promotion.host  = location_[static_cast<std::size_t>(first_record + expert)].host;
        promotion.entry = entry;
        promotion_after =
            std::max(promotion_after, host_written_by_[static_cast<std::size_t>(promotion.host)]);
        for (const std::int32_t written : {promotion.entry, promotion.move_to}) {
            if (written >= 0 && !is_copy_slot(written)) {
                promotion_after =
                    std::max(promotion_after, vram_freed_by_[static_cast<std::size_t>(written)]);
            }
        }
        slots[static_cast<std::size_t>(expert)] = device_word(entry_address(entry));
        promotions[promoted++]                  = promotion;
        ++lookups.promotions;
    };
    std::size_t next = 0; // the first of `uncached` without a destination
    if (decode_width) {
        const std::size_t wanted =
            std::min(uncached_count, static_cast<std::size_t>(kDecodePromotions));
        for (; next < wanted && !free_copy_slots_.empty(); ++next) {
            const std::int32_t entry = vram_slots_ + free_copy_slots_.back();
            free_copy_slots_.pop_back();
            fill_entry(entry, first_record + uncached[next]);
            promote(uncached[next], entry, {});
        }
        std::array<Victim, kDecodePromotions> victims;
        const std::size_t found =
            find_victims(std::span(victims).first(wanted - next), routed_record);
        // Clean victims first: a clean record that gives up its host slot below is then never one
        // of the victims.
        const auto exclusive = std::stable_partition(
            victims.begin(), victims.begin() + static_cast<std::ptrdiff_t>(found),
            [&](const Victim& victim) {
                return entry_exclusive_[static_cast<std::size_t>(victim.entry)] == 0.0F;
            });
        for (auto victim = victims.begin(); victim != exclusive; ++victim, ++next) {
            // Every earlier reader of the entry has completed (prepare's precondition), so the
            // promotion overwrites it in place.
            static_cast<void>(empty_entry(victim->entry));
            fill_entry(victim->entry, first_record + uncached[next]);
            promote(uncached[next], victim->entry, {});
        }
        const auto last = victims.begin() + static_cast<std::ptrdiff_t>(found);
        for (auto victim = exclusive; victim != last && !spare_slots_.empty(); ++victim, ++next) {
            const std::int64_t record = first_record + uncached[next];
            const std::int32_t spare  = spare_slots_.front();
            spare_slots_.pop_front();
            const std::int64_t evicted = empty_entry(victim->entry);
            Promotion promotion{.evict_from = victim->entry};
            // The evicted record takes the host slot of a clean record: the most used one, or,
            // when the call routes every clean record, the promoted record itself.
            const std::int32_t donor = most_used_clean_entry(routed_record);
            std::int32_t destination = spare;
            if (donor < 0) {
                promote(uncached[next], destination, promotion);
                fill_entry(destination, record);
                promotions[promoted - 1].evict_to = release_host_slot(record);
            } else {
                if (is_copy_slot(donor)) {
                    promotion.move_from       = donor;
                    promotion.move_to         = spare;
                    destination               = donor;
                    const std::int64_t moving = empty_entry(donor);
                    fill_entry(spare, moving);
                    promotion.evict_to = release_host_slot(moving);
                } else {
                    promotion.evict_to =
                        release_host_slot(entry_owner_[static_cast<std::size_t>(donor)]);
                }
                fill_entry(destination, record);
                promote(uncached[next], destination, promotion);
            }
            hold_host_slot(evicted, promotions[promoted - 1].evict_to);
            ++evicting;
            ++stats_.decode_evictions;
        }
    } else {
        // Prefill fills the staging slots and the spares only for this pass's calls. The next
        // prepare follows their completion, so the slots are free again and the host records
        // remain the durable copies.
        for (; next < uncached_count && next < static_cast<std::size_t>(kStagingSlots); ++next) {
            promote(uncached[next],
                    vram_slots_ + first_staging_slot_ + static_cast<std::int32_t>(next), {});
        }
        for (const std::int32_t spare : spare_slots_) {
            if (next == uncached_count) { break; }
            promote(uncached[next++], spare, {});
        }
    }
    for (; next < uncached_count; ++next) {
        const Location& where = location_[static_cast<std::size_t>(first_record + uncached[next])];
        mapped_after =
            std::max(mapped_after, host_written_by_[static_cast<std::size_t>(where.host)]);
        ++lookups.mapped_reads;
    }

    PreparedExperts prepared;
    auto* const operands = static_cast<std::int64_t*>(operands_.p);
    prepared.table       = Tensor(operands, DType::I64, {kExperts});
    if (promoted > 0) {
        cudaStream_t promotion = promotion_stream_.get();
        wait_for_eviction(promotion, promotion_after);
        const std::span<const Promotion> copies(promotions.data(), promoted);
        for (const Promotion& p : copies) {
            // The stream runs in order: a moving record leaves its copy slot before the promoted
            // record overwrites it, and after any earlier promotion that filled it.
            if (p.move_from >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(entry_address(p.move_to), entry_address(p.move_from),
                                           kRecordBytes, cudaMemcpyDeviceToDevice, promotion));
            }
            CUDA_CHECK(cudaMemcpyAsync(entry_address(p.entry), host_address(p.host), kRecordBytes,
                                       cudaMemcpyHostToDevice, promotion));
        }
        // The deferral makes `stream` wait for this event, so later calls also read the moved
        // records after their copies.
        CUDA_CHECK(cudaEventRecord(promoted_.get(), promotion));
        if (evicting > 0) {
            cudaStream_t eviction = eviction_stream_.get();
            // An eviction overwrites a host slot once every promotion that reads it, in this call
            // or an earlier one, has completed. Every earlier reader of the bank has completed
            // (prepare's precondition), so nothing reads the VRAM slot after the eviction frees
            // it as a spare.
            CUDA_CHECK(cudaStreamWaitEvent(eviction, promoted_.get(), 0));
            const std::uint64_t batch = eviction_batches_ + 1;
            for (const Promotion& p : copies) {
                if (p.evict_from < 0) { continue; }
                CUDA_CHECK(cudaMemcpyAsync(host_address(p.evict_to), vram_address(p.evict_from),
                                           kRecordBytes, cudaMemcpyDeviceToHost, eviction));
                vram_freed_by_[static_cast<std::size_t>(p.evict_from)] = batch;
                host_written_by_[static_cast<std::size_t>(p.evict_to)] = batch;
                spare_slots_.push_back(p.evict_from);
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
    copy_device_rows_async(operands, operand_bytes, table, operand_bytes, operand_bytes, 1,
                           side_stream);
    CUDA_CHECK(cudaEventRecord(operands_ready_.get(), side_stream));
    CUDA_CHECK(cudaStreamWaitEvent(stream, operands_ready_.get(), 0));
    return prepared;
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
