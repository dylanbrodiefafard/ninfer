#include "targets/mistral5/impl/runtime/expert_cache_residency.h"

#include "targets/mistral5/impl/runtime/expert_record_reader.h"
#include "targets/mistral5/impl/runtime/forward.h"

#include "core/device.h"
#include "core/device_copy.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {
namespace {

using mistral5::CacheFill;
using mistral5::CachePlan;
using mistral5::ExpertHome;

constexpr std::size_t kColumnBytes = sizeof(std::int64_t) * ExpertCacheResidency::kExperts;
// Records staged per layer and full sub-chunk, in proportion for fewer columns. A record takes 0.24
// ms of the link, and the mixers between a layer's routing and its experts take at least 3.0 ms per
// 4,096 tokens (measured, RTX 5090 at Gen4 x8), so the experts do not wait for this many.
constexpr std::size_t kStagedPerSubChunk = 10;

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(std::string("expert cache residency: ") + message); }
}

std::int64_t address(const std::byte* pointer) {
    return static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(pointer));
}

// Whether anything routes through `record`: the draft head's layer runs only with the drafter.
bool routable(std::int64_t record, MtpExecution mtp) {
    return record < ExpertCacheResidency::kTrunkRecords || mtp == MtpExecution::Enabled;
}

bool in_host_pool(const mistral5::ExpertPlacement& placement, std::int64_t record,
                  MtpExecution mtp) {
    const auto r = static_cast<std::size_t>(record);
    return routable(record, mtp) &&
           (placement.home[r] == ExpertHome::Host ||
            (placement.home[r] != ExpertHome::Primary && placement.host_copy[r]));
}

std::int64_t primary_records(const mistral5::ExpertPlacement& placement, MtpExecution mtp) {
    std::int64_t count = 0;
    for (std::int64_t r = 0; r < ExpertCacheResidency::kRecords; ++r) {
        const bool primary = placement.home[static_cast<std::size_t>(r)] == ExpertHome::Primary;
        require(primary || r < ExpertCacheResidency::kTrunkRecords || mtp == MtpExecution::Disabled,
                "the drafter's records must be at home on the primary");
        count += primary && routable(r, mtp) ? 1 : 0;
    }
    return count;
}

} // namespace

// --- ExpertStaging ------------------------------------------------------------------------------

ExpertStaging::~ExpertStaging() {
    if (owner_ != nullptr) { owner_->end_staging(compute_); }
}

ExpertStaging::ExpertStaging(ExpertStaging&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), compute_(other.compute_) {}

ExpertStaging& ExpertStaging::operator=(ExpertStaging&& other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr) { owner_->end_staging(compute_); }
        owner_   = std::exchange(other.owner_, nullptr);
        compute_ = other.compute_;
    }
    return *this;
}

// --- Construction -------------------------------------------------------------------------------

std::size_t ExpertCacheResidency::host_pool_bytes(const mistral5::ExpertPlacement& placement,
                                                  MtpExecution mtp) {
    require(placement.home.size() == static_cast<std::size_t>(kRecords) &&
                placement.host_copy.size() == static_cast<std::size_t>(kRecords),
            "the placement needs one entry per record");
    std::size_t records = 0;
    for (std::int64_t r = 0; r < kRecords; ++r) {
        records += in_host_pool(placement, r, mtp) ? std::size_t{1} : std::size_t{0};
    }
    return records * kRecordBytes;
}

ExpertCacheResidency::ExpertCacheResidency(const ExpertRecordFile& file,
                                           const mistral5::ExpertPlacement& placement,
                                           std::span<const double> column_rates,
                                           const ExpertCacheOptions& options, MtpExecution mtp,
                                           std::span<std::byte* const> extent_slots,
                                           std::int32_t slots_per_extent, cudaStream_t compute)
    // A placement without host records still gets a valid, empty pool.
    : bank_readers_(options.bank_readers),
      host_records_(std::max(host_pool_bytes(placement, mtp), kRecordBytes),
                    artifact::Reader::direct_io_alignment),
      home_(placement.home.begin(), placement.home.begin() + kTrunkRecords),
      home_slot_(static_cast<std::size_t>(kRecords), nullptr),
      host_slot_(static_cast<std::size_t>(kRecords), -1),
      operands_(2 * kColumnBytes * static_cast<std::size_t>(Geometry::routed_layers)),
      prefill_operands_(kColumnBytes * static_cast<std::size_t>(Geometry::routed_layers)),
      table_(static_cast<std::size_t>(kRecords), 0),
      prefill_table_(static_cast<std::size_t>(kRecords), 0),
      mirror_shares_(static_cast<std::size_t>(Geometry::moe_blocks),
                     mistral5::ExpertCachePolicy::kMirrorShares),
      changed_(static_cast<std::size_t>(Geometry::routed_layers), true),
      prefill_lookup_counts_(static_cast<std::size_t>(kTrunkRecords), 0) {
    require(file.range.bytes == static_cast<std::uint64_t>(kRecords) * kRecordBytes,
            "the record range does not hold every record");
    require(slots_per_extent > 0
                ? extent_slots.size() % static_cast<std::size_t>(slots_per_extent) == 0
                : extent_slots.empty(),
            "the extents' slots do not divide into extents");
    const std::int64_t homes = primary_records(placement, mtp);
    require(options.primary_slots >= homes, "the primary's slots do not hold its records");
    mistral5::ExpertCacheConfig config = options.cache;
    config.layers                      = Geometry::moe_blocks;
    config.experts                     = kExperts;
    config.fixed_slots                 = options.primary_slots - static_cast<std::int32_t>(homes);
    config.slots_per_extent            = slots_per_extent;
    config.bank_mirrors                = !bank_readers_.empty();
    require(std::ranges::find(bank_readers_, nullptr) == bank_readers_.end(),
            "mirrors from the banks need every helper's reader");
    config.extents = slots_per_extent > 0
                         ? static_cast<std::int32_t>(extent_slots.size()) / slots_per_extent
                         : 0;
    mistral5::ExpertPlacement trunk{
        .home      = home_,
        .host_copy = {placement.host_copy.begin(), placement.host_copy.begin() + kTrunkRecords}};
    policy_          = std::make_unique<mistral5::ExpertCachePolicy>(config, std::move(trunk),
                                                                     options.savings, column_rates);
    primary_records_ = DeviceBuffer(static_cast<std::size_t>(options.primary_slots) * kRecordBytes);

    for (std::int32_t l = 0; l < Geometry::routed_layers; ++l) {
        demand_ready_.emplace_back(cudaEventDisableTiming);
    }
    const auto in_flight = std::max(
        static_cast<std::size_t>(std::max(config.fills_after_reads, config.fills_after_quiet)),
        bank_readers_.empty() ? std::size_t{0} : kExpertBankCopies);
    require(bank_readers_.empty() || in_flight == kExpertBankCopies,
            "more background copies than buffers for bank records");
    for (std::size_t i = 0; i < in_flight; ++i) {
        fill_events_.emplace_back(cudaEventDisableTiming);
        free_fill_events_.push_back(i);
    }

    // The home slots, then the cache's fixed slots, in one allocation; then the extents' slots.
    auto* const primary = static_cast<std::byte*>(primary_records_.p);
    std::vector<std::int64_t> reads;
    std::vector<std::byte*> destinations;
    std::size_t home_slots = 0;
    std::int32_t pooled    = 0;
    for (std::int64_t record = 0; record < kRecords; ++record) {
        const auto r = static_cast<std::size_t>(record);
        if (!routable(record, mtp)) { continue; }
        if (placement.home[r] == ExpertHome::Primary) {
            home_slot_[r] = primary + home_slots++ * kRecordBytes;
            reads.push_back(record);
            destinations.push_back(home_slot_[r]);
        } else if (in_host_pool(placement, record, mtp)) {
            host_slot_[r] = pooled++;
            reads.push_back(record);
            destinations.push_back(host_address(record));
        }
    }
    for (std::int32_t slot = 0; slot < config.fixed_slots; ++slot) {
        cache_slot_.push_back(primary +
                              (home_slots + static_cast<std::size_t>(slot)) * kRecordBytes);
    }
    cache_slot_.insert(cache_slot_.end(), extent_slots.begin(), extent_slots.end());
    for (std::vector<std::uint32_t>& mask : helper_mask_) {
        mask.assign(static_cast<std::size_t>(Geometry::moe_blocks) * kMaskWords, 0);
    }
    artifact::Reader reader(file.path);
    read_expert_records(reader, file.range, kRecordBytes, reads, destinations);

    // The extents' slots are KV pages whose startup writes may still be in flight.
    CUDA_CHECK(cudaDeviceSynchronize());
    slots_emptied(compute);
    const CachePlan warm = policy_->plan_fills(std::numeric_limits<std::int32_t>::max());
    for (const CacheFill& fill : warm.fills) {
        const std::byte* source = nullptr;
        if (host_slot_[static_cast<std::size_t>(fill.record)] >= 0) {
            source = host_address(fill.record);
        } else {
            // One after the other through the first buffer, about half a millisecond each: with an
            // empty KV pool a second or two for all.
            CUDA_CHECK(cudaStreamSynchronize(fill_stream_.get()));
            ExpertBankReader& bank = bank_reader(fill.record);
            bank.read(0, fill.record);
            while (!bank.arrived(0)) { std::this_thread::yield(); }
            source = bank.buffer(0);
        }
        CUDA_CHECK(cudaMemcpyAsync(cache_slot_[static_cast<std::size_t>(fill.slot)], source,
                                   kRecordBytes, cudaMemcpyHostToDevice, fill_stream_.get()));
        policy_->fill_done(fill.slot);
    }
    CUDA_CHECK(cudaStreamSynchronize(fill_stream_.get()));
    for (std::int32_t record = 0; record < static_cast<std::int32_t>(kRecords); ++record) {
        update_entry(record);
        prefill_table_[static_cast<std::size_t>(record)] = uncached_entry(record);
    }
    CUDA_CHECK(cudaMemcpy(prefill_operands_.p, prefill_table_.data(),
                          prefill_table_.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
}

ExpertCacheResidency::~ExpertCacheResidency() {
    // Copies on both streams use memory that is released before the streams.
    static_cast<void>(cudaStreamSynchronize(demand_stream_.get()));
    static_cast<void>(cudaStreamSynchronize(fill_stream_.get()));
    static_cast<void>(cudaStreamSynchronize(prefill_stream_.get()));
}

// --- Tables -------------------------------------------------------------------------------------

void ExpertCacheResidency::require_usable() const {
    if (failure_) { std::rethrow_exception(failure_); }
}

void ExpertCacheResidency::fail(std::exception_ptr cause) noexcept {
    const std::lock_guard lock(mutex_);
    if (!failure_) {
        round_counts_.discard();
        failure_ = std::move(cause);
    }
}

template <class Change>
decltype(auto) ExpertCacheResidency::guarded(Change&& change) {
    const std::lock_guard lock(mutex_);
    require_usable();
    try {
        return std::forward<Change>(change)();
    } catch (...) {
        fail(std::current_exception());
        throw;
    }
}

std::byte* ExpertCacheResidency::host_address(std::int64_t record) const {
    return static_cast<std::byte*>(host_records_.data()) +
           static_cast<std::size_t>(host_slot_[static_cast<std::size_t>(record)]) * kRecordBytes;
}

std::int64_t ExpertCacheResidency::uncached_entry(std::int32_t record) const {
    const auto r = static_cast<std::size_t>(record);
    if (home_slot_[r] != nullptr) { return address(home_slot_[r]); }
    return record < kTrunkRecords && home_[r] == ExpertHome::Host ? address(host_address(record))
                                                                  : 0;
}

std::int64_t ExpertCacheResidency::entry(std::int32_t record) const {
    if (home_slot_[static_cast<std::size_t>(record)] != nullptr || record >= kTrunkRecords) {
        return uncached_entry(record);
    }
    if (const std::int32_t slot = policy_->slot_of(record); slot >= 0) {
        return address(cache_slot_[static_cast<std::size_t>(slot)]);
    }
    return uncached_entry(record);
}

void ExpertCacheResidency::update_entry(std::int32_t record) {
    const auto r            = static_cast<std::size_t>(record);
    const std::int64_t want = entry(record);
    const auto layer        = static_cast<std::size_t>(record / kExperts);
    changed_[layer]         = changed_[layer] || table_[r] != want;
    table_[r]               = want;
    if (record >= kTrunkRecords || home_[r] == ExpertHome::Primary ||
        home_[r] == ExpertHome::Host) {
        return;
    }
    const auto expert = static_cast<std::uint32_t>(record % kExperts);
    std::uint32_t& word =
        helper_mask_[static_cast<std::size_t>(home_[r])][layer * kMaskWords + expert / 32];
    const std::uint32_t bit = std::uint32_t{1} << (expert % 32);
    word = want == 0 || !policy_->mirror_computes(record) ? word | bit : word & ~bit;
}

void ExpertCacheResidency::update_shares() {
    for (std::int32_t layer = 0; layer < Geometry::moe_blocks; ++layer) {
        const std::int32_t shares = policy_->mirror_share(layer);
        if (std::exchange(mirror_shares_[static_cast<std::size_t>(layer)], shares) == shares) {
            continue;
        }
        for (std::int32_t e = 0; e < kExperts; ++e) { update_entry(layer * kExperts + e); }
    }
}

std::span<const std::uint32_t> ExpertCacheResidency::helper_mask(ExpertHome helper) const {
    require(helper != ExpertHome::Primary && helper != ExpertHome::Host, "not a helper");
    return helper_mask_[static_cast<std::size_t>(helper)];
}

ExpertCacheResidency::UploadRing::UploadRing(std::size_t columns) : memory(columns * kColumnBytes) {
    for (std::size_t i = 0; i < columns; ++i) { uploaded.emplace_back(cudaEventDisableTiming); }
}

void ExpertCacheResidency::UploadRing::upload(std::span<const std::int64_t> column,
                                              std::int64_t* destination, cudaStream_t compute) {
    cudaEvent_t const read = uploaded[next].get();
    // A never recorded event counts as complete.
    CUDA_CHECK(cudaEventSynchronize(read));
    auto* const staged = static_cast<std::byte*>(memory.data()) + next * kColumnBytes;
    std::memcpy(staged, column.data(), kColumnBytes);
    // A kernel copies it: a DMA would queue behind the record copies on the same engine.
    copy_device_rows_async(destination, kColumnBytes, staged, kColumnBytes, kColumnBytes, 1,
                           compute);
    CUDA_CHECK(cudaEventRecord(read, compute));
    next = (next + 1) % uploaded.size();
}

void ExpertCacheResidency::publish(cudaStream_t compute) {
    guarded([&] {
        policy_->require_settled();
        if (round_counted_) {
            throw std::logic_error("expert cache residency: round awaits settlement");
        }
#ifndef NDEBUG
        // A stale entry would give wrong answers without an error.
        for (std::int32_t record = 0; record < static_cast<std::int32_t>(kRecords); ++record) {
            if (table_[static_cast<std::size_t>(record)] != entry(record)) {
                throw std::logic_error("expert cache residency: stale table entry of record " +
                                       std::to_string(record));
            }
        }
#endif
        for (std::size_t layer = 0; layer < changed_.size(); ++layer) {
            if (!changed_[layer]) { continue; }
            uploads_.upload(std::span(table_).subspan(layer * kExperts, kExperts),
                            static_cast<std::int64_t*>(operands_.p) + layer * kExperts, compute);
            changed_[layer] = false;
        }
    });
}

void ExpertCacheResidency::select_return_band(std::int32_t columns) {
    guarded([&] {
        policy_->require_settled();
        policy_->select_return_band(columns);
        update_shares();
    });
}

PublishedExpertTable ExpertCacheResidency::begin_published_round(cudaStream_t compute) {
    return guarded([&] {
        publish(compute);
        policy_->begin_published_round();
        return PublishedExpertTable(static_cast<std::int64_t*>(operands_.p));
    });
}

void ExpertCacheResidency::account_fixed_home(std::size_t record, ExpertCacheUses& uses) const {
    const auto home = record < kTrunkRecords ? home_[record] : ExpertHome::Primary;
    count_fixed_home(uses, record, home, helper_mask_[static_cast<std::size_t>(home)]);
}

void ExpertCacheResidency::account_round(const mistral5::RoundUse& trunk,
                                         std::int32_t draft_columns,
                                         std::span<const std::int32_t> drafts) {
    guarded([&] {
        if (round_counted_) {
            throw std::logic_error("expert cache residency: round counted twice");
        }
        if (policy_->published_round()) {
            round_counts_.collect_published(trunk.columns, trunk.expert_ids, draft_columns, drafts,
                                            [this](std::size_t record, ExpertCacheUses& uses) {
                                                account_fixed_home(record, uses);
                                            });
        }
        policy_->count_round(trunk);
        round_counts_.apply();
        round_counted_ = true;
    });
}

// --- Plans --------------------------------------------------------------------------------------

void ExpertCacheResidency::slots_emptied(cudaStream_t compute) {
    CUDA_CHECK(cudaEventRecord(emptied_.get(), compute));
}

void ExpertCacheResidency::carry_out(const CachePlan& plan, cudaStream_t compute) {
    for (const std::int32_t record : plan.dropped) { update_entry(record); }
    for (const mistral5::CacheMove& move : plan.moves) { update_entry(move.record); }
    for (const CacheFill& cancelled : plan.cancelled) {
        const auto fill =
            std::ranges::find_if(fills_, [&](const Fill& f) { return f.copy == cancelled; });
        if (fill == fills_.end()) {
            throw std::logic_error("expert cache residency: a cancelled copy is not in flight");
        }
        if (fill->stage == Fill::Stage::FromBank) {
            // Its slot is free at once, its buffer when the helper has filled it.
            fill->stage = Fill::Stage::Abandoned;
            fill->copy  = {};
            continue;
        }
        CUDA_CHECK(cudaStreamWaitEvent(compute, fill_events_[fill->event].get(), 0));
        // The copy still reads its source, which may be a buffer.
        fill->stage = Fill::Stage::Cancelled;
        fill->copy  = {};
    }
    for (const mistral5::CacheMove& move : plan.moves) {
        CUDA_CHECK(cudaMemcpyAsync(cache_slot_[static_cast<std::size_t>(move.to)],
                                   cache_slot_[static_cast<std::size_t>(move.from)], kRecordBytes,
                                   cudaMemcpyDeviceToDevice, compute));
    }
    if (!plan.dropped.empty() || !plan.moves.empty() || !plan.cancelled.empty()) {
        slots_emptied(compute);
    }
    start_fills(plan.fills);
}

ExpertBankReader& ExpertCacheResidency::bank_reader(std::int32_t record) const {
    const auto helper = helper_of(home_[static_cast<std::size_t>(record)]);
    if (!helper) {
        throw std::logic_error("expert cache residency: a bank read of a record of no helper");
    }
    return *bank_readers_.at(*helper);
}

void ExpertCacheResidency::copy_to_slot(const Fill& fill, const std::byte* source) {
    cudaStream_t const stream = fill_stream_.get();
    CUDA_CHECK(cudaStreamWaitEvent(stream, emptied_.get(), 0));
    CUDA_CHECK(cudaMemcpyAsync(cache_slot_[static_cast<std::size_t>(fill.copy.slot)], source,
                               kRecordBytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(fill_events_[fill.event].get(), stream));
}

std::int32_t ExpertCacheResidency::fill_limit() const {
    return static_cast<std::int32_t>(fill_events_.size()) -
           static_cast<std::int32_t>(
               std::ranges::count(fills_, mistral5::CacheFill{}, &Fill::copy));
}

void ExpertCacheResidency::start_fills(const std::vector<CacheFill>& fills) {
    for (const CacheFill& copy : fills) {
        Fill fill{.copy = copy, .event = free_fill_events_.back()};
        free_fill_events_.pop_back();
        if (host_slot_[static_cast<std::size_t>(copy.record)] >= 0) {
            copy_to_slot(fill, host_address(copy.record));
        } else {
            fill.stage  = Fill::Stage::FromBank;
            fill.reader = &bank_reader(copy.record);
            fill.reader->read(fill.event, copy.record);
        }
        fills_.push_back(fill);
    }
}

void ExpertCacheResidency::finish_fills() {
    for (std::size_t i = 0; i < fills_.size();) {
        if (!advance_fill(fills_[i])) {
            ++i;
            continue;
        }
        free_fill_events_.push_back(fills_[i].event);
        fills_.erase(fills_.begin() + static_cast<std::ptrdiff_t>(i));
    }
}

bool ExpertCacheResidency::link_taken() const {
    // A record that a helper still reads from its bank is not on the primary's link.
    return prefill_open_ || std::ranges::any_of(fills_, [&](const Fill& fill) {
               if (fill.stage == Fill::Stage::FromBank || fill.stage == Fill::Stage::Abandoned) {
                   return false;
               }
               const cudaError_t status = cudaEventQuery(fill_events_[fill.event].get());
               if (status == cudaErrorNotReady) { return true; }
               CUDA_CHECK(status);
               return false;
           });
}

bool ExpertCacheResidency::advance_fill(Fill& fill) {
    if (fill.stage == Fill::Stage::FromBank || fill.stage == Fill::Stage::Abandoned) {
        if (!fill.reader->arrived(fill.event)) { return false; }
        if (fill.stage == Fill::Stage::Abandoned) { return true; }
        copy_to_slot(fill, fill.reader->buffer(fill.event));
        fill.stage = Fill::Stage::ToSlot;
        return false;
    }
    const cudaError_t status = cudaEventQuery(fill_events_[fill.event].get());
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    if (fill.stage == Fill::Stage::ToSlot) {
        policy_->fill_done(fill.copy.slot);
        update_entry(fill.copy.record);
    }
    return true;
}

void ExpertCacheResidency::settle(std::span<const float> waits_us, std::int32_t max_fills,
                                  cudaStream_t compute) {
    guarded([&] {
        if (!round_counted_) { throw std::logic_error("expert cache residency: uncounted round"); }
        finish_fills();
        const CachePlan plan = policy_->settle_counted(waits_us, std::min(max_fills, fill_limit()),
                                                       max_fills > 0 ? fill_limit() : 0);
        update_shares();
        for (const std::int32_t record : changed_records_) { update_entry(record); }
        changed_records_.clear();
        carry_out(plan, compute);
        round_counts_.commit();
        round_counted_ = false;
    });
}

bool ExpertCacheResidency::plan_fills(cudaStream_t compute) {
    return guarded([&] {
        policy_->require_settled();
        finish_fills();
        carry_out(policy_->plan_fills(fill_limit()), compute);
        return !fills_.empty();
    });
}

ExpertStaging ExpertCacheResidency::begin_staging(cudaStream_t compute) {
    return guarded([&] {
        if (!staging_.empty()) {
            throw std::logic_error(
                "expert cache residency: another prefill holds the staging slots");
        }
        const CachePlan plan =
            policy_->begin_staging(std::numeric_limits<std::int32_t>::max(), staging_);
        ExpertStaging hold(*this, compute);
        carry_out(plan, compute);
        CUDA_CHECK(cudaEventRecord(staging_emptied_.get(), compute));
        return hold;
    });
}

void ExpertCacheResidency::end_staging(cudaStream_t compute) noexcept {
    const std::lock_guard lock(mutex_);
    try {
        policy_->end_staging();
        staging_.clear();
        slots_emptied(compute);
    } catch (...) { fail(std::current_exception()); }
}

void ExpertCacheResidency::reclaim(std::span<const std::int32_t> extents, cudaStream_t compute) {
    guarded([&] { carry_out(policy_->reclaim(extents), compute); });
}

void ExpertCacheResidency::return_extents(std::span<const std::int32_t> extents,
                                          cudaStream_t compute) {
    // Lanes are closed after a failure too, which must not hide its cause.
    const std::lock_guard lock(mutex_);
    if (failure_) { return; }
    guarded([&] {
        policy_->give_back(extents);
        slots_emptied(compute);
    });
}

// --- Calls --------------------------------------------------------------------------------------

PreparedExperts ExpertCacheResidency::prepare(std::int32_t layer,
                                              std::span<const std::int32_t> expert_ids,
                                              ExpertTraffic traffic, cudaStream_t compute) {
    require(layer >= 0 && layer < Geometry::routed_layers, "layer out of range");
    RouteCounts routes{};
    for (const std::int32_t expert : expert_ids) {
        require(expert >= 0 && expert < kExperts, "expert out of range");
        ++routes[static_cast<std::size_t>(expert)];
    }
    if (traffic == ExpertTraffic::Decode) {
        return guarded([&] { return prepare_round(layer, expert_ids, routes, compute); });
    }
    PreparedExperts prepared;
    std::vector<CacheFill> staged;
    const std::size_t columns = expert_ids.size() / static_cast<std::size_t>(Geometry::moe.top_k);
    prepared.table = guarded([&] { return plan_prefill(layer, routes, columns, staged, compute); });
    try {
        stage(staged, compute);
    } catch (...) {
        fail(std::current_exception());
        throw;
    }
    return prepared;
}

PreparedExperts ExpertCacheResidency::prepare_round(std::int32_t layer,
                                                    std::span<const std::int32_t> expert_ids,
                                                    const RouteCounts& routes,
                                                    cudaStream_t compute) {
    const auto l = static_cast<std::size_t>(layer);
    if (changed_[l]) {
        throw std::logic_error("expert cache residency: the expert table of layer " +
                               std::to_string(layer) + " changed and was not published");
    }
    ExpertCacheUses& uses = round_counts_.pending_uses();
    std::vector<std::int32_t> absent;
    for (std::int32_t expert = 0; expert < kExperts; ++expert) {
        const std::int32_t count = routes[static_cast<std::size_t>(expert)];
        if (count == 0) { continue; }
        const std::int32_t record = layer * kExperts + expert;
        const auto r              = static_cast<std::size_t>(record);
        if (record >= kTrunkRecords && home_slot_[r] == nullptr) {
            throw std::logic_error("expert cache residency: a draft step without the drafter");
        }
        if (record >= kTrunkRecords || home_[r] != ExpertHome::Host) {
            account_fixed_home(r, uses);
        } else if (policy_->slot_of(record) >= 0) {
            ++uses.tail_copies;
        } else {
            absent.push_back(expert);
        }
        round_counts_.add(r, static_cast<std::uint32_t>(count));
    }
    std::vector<CacheFill> copies;
    if (layer < Geometry::moe_blocks) {
        policy_->begin_layer(layer, expert_ids);
        const bool in_place = !absent.empty() && link_taken();
        for (const std::int32_t expert : absent) {
            const std::int32_t record = layer * kExperts + expert;
            if (in_place) {
                policy_->read_in_place(record);
                continue;
            }
            const auto claim = policy_->claim_demand(record);
            // The table still names the slot, but only for a layer that has run.
            if (claim.dropped >= 0) { changed_records_.push_back(claim.dropped); }
            if (claim.slot < 0) { continue; }
            copies.push_back({record, claim.slot});
            changed_records_.push_back(record);
        }
    }
    uses.demand_copies += copies.size();
    uses.mapped_reads += absent.size() - copies.size();

    auto* const operands = static_cast<std::int64_t*>(operands_.p);
    PreparedExperts prepared;
    prepared.table = Tensor(operands + l * kExperts, DType::I64, {kExperts});
    if (copies.empty()) { return prepared; }
    cudaStream_t const stream = demand_stream_.get();
    std::array<std::int64_t, kExperts> slots{};
    CUDA_CHECK(cudaStreamWaitEvent(stream, emptied_.get(), 0));
    for (const CacheFill& copy : copies) {
        std::byte* const slot = cache_slot_[static_cast<std::size_t>(copy.slot)];
        slots[static_cast<std::size_t>(copy.record % kExperts)] = address(slot);
        CUDA_CHECK(cudaMemcpyAsync(slot, host_address(copy.record), kRecordBytes,
                                   cudaMemcpyHostToDevice, stream));
    }
    cudaEvent_t const ready = demand_ready_[l].get();
    CUDA_CHECK(cudaEventRecord(ready, stream));
    std::int64_t* const column =
        operands + (static_cast<std::size_t>(Geometry::routed_layers) + l) * kExperts;
    uploads_.upload(slots, column, compute);
    prepared.deferral = {.slots = Tensor(column, DType::I64, {kExperts}), .ready = ready};
    prepared.deferred = true;
    return prepared;
}

Tensor ExpertCacheResidency::plan_prefill(std::int32_t layer, const RouteCounts& routes,
                                          std::size_t columns, std::vector<CacheFill>& staged,
                                          cudaStream_t compute) {
    // The readers of the layer before have finished (RoutedExpertStore::prepare).
    policy_->unpin_all();
    const auto l           = static_cast<std::size_t>(layer);
    ExpertCacheUses& uses  = prefill_uses_;
    const std::span column = std::span(prefill_table_).subspan(l * kExperts, kExperts);
    bool changed           = false;
    const auto name        = [&](std::int32_t expert, const std::byte* record) {
        std::int64_t& entry = column[static_cast<std::size_t>(expert)];
        changed             = changed || entry != address(record);
        entry               = address(record);
    };
    std::vector<std::int32_t> absent;
    for (std::int32_t expert = 0; expert < kExperts; ++expert) {
        const auto e = static_cast<std::size_t>(expert);
        if (routes[e] == 0) { continue; }
        const std::int32_t record = layer * kExperts + expert;
        const auto r              = static_cast<std::size_t>(record);
        if (record < kTrunkRecords) {
            prefill_lookup_counts_[r] += static_cast<std::uint64_t>(routes[e]);
        }
        if (home_slot_[r] != nullptr) {
            ++uses.homes;
            continue;
        }
        if (record >= kTrunkRecords) {
            throw std::logic_error("expert cache residency: a draft step without the drafter");
        }
        if (const auto helper = helper_of(home_[r])) {
            // Prefill splits by home, even for mirrored routes.
            ++uses.helpers[*helper];
            continue;
        }
        if (const std::int32_t slot = policy_->slot_of(record); slot >= 0) {
            policy_->pin(slot);
            name(expert, cache_slot_[static_cast<std::size_t>(slot)]);
            ++uses.tail_copies;
        } else {
            absent.push_back(expert);
        }
    }
    std::ranges::stable_sort(absent, [&](std::int32_t a, std::int32_t b) {
        return routes[static_cast<std::size_t>(a)] > routes[static_cast<std::size_t>(b)];
    });
    constexpr auto kSubChunk = static_cast<std::size_t>(Forward::kSubChunkTokens);
    const std::size_t count =
        std::min({absent.size(), staging_.size(), kStagedPerSubChunk * columns / kSubChunk});
    for (std::size_t i = 0; i < absent.size(); ++i) {
        const std::int32_t record = layer * kExperts + absent[i];
        if (i < count) {
            staged.push_back({record, staging_[i]});
            name(absent[i], cache_slot_[static_cast<std::size_t>(staging_[i])]);
        } else {
            name(absent[i], host_address(record));
        }
    }
    uses.demand_copies += count;
    uses.mapped_reads += absent.size() - count;
    // An entry of an expert that is not routed may name a slot of another record by now; nothing
    // reads it.
    std::int64_t* const uploaded = static_cast<std::int64_t*>(prefill_operands_.p) + l * kExperts;
    if (changed) { prefill_uploads_.upload(column, uploaded, compute); }
    return Tensor(uploaded, DType::I64, {kExperts});
}

void ExpertCacheResidency::stage(std::span<const CacheFill> records, cudaStream_t compute) {
    if (records.empty()) { return; }
    cudaStream_t const stream = prefill_stream_.get();
    CUDA_CHECK(cudaStreamWaitEvent(stream, staging_emptied_.get(), 0));
    for (const CacheFill& copy : records) {
        CUDA_CHECK(cudaEventSynchronize(staged_.get()));
        CUDA_CHECK(cudaMemcpyAsync(cache_slot_[static_cast<std::size_t>(copy.slot)],
                                   host_address(copy.record), kRecordBytes, cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaEventRecord(staged_.get(), stream));
    }
    CUDA_CHECK(cudaStreamWaitEvent(compute, staged_.get(), 0));
}

void ExpertCacheResidency::begin_prefill_step() {
    guarded([&] { prefill_open_ = true; });
}

void ExpertCacheResidency::end_prefill_step() noexcept {
    const std::lock_guard lock(mutex_);
    prefill_open_ = false;
    policy_->unpin_all();
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
