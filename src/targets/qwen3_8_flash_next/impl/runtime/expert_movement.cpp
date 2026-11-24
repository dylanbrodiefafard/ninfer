#include "runtime/expert_movement.h"

#include "runtime/expert_helper.h"
#include "runtime/expert_helper_placement.h"
#include "runtime/expert_residency.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen3_8_flash_next {
namespace {

using ops::MoeExpertCodec;

bool event_complete(cudaEvent_t event) {
    const cudaError_t status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) { return false; }
    CUDA_CHECK(status);
    return true;
}

std::size_t record_bytes(MoeExpertCodec codec) {
    return static_cast<std::size_t>(ops::moe_expert_record_bytes(codec));
}

// NOLINTNEXTLINE(performance-no-int-to-ptr): directory slots hold device addresses.
void* device_pointer(std::uint64_t address) { return reinterpret_cast<void*>(address); }

std::size_t kind_index(ExpertExchangeKind kind) { return static_cast<std::size_t>(kind); }

enum class Edge : std::uint8_t { PrimaryToRam, RamToPrimary, HelperToRam, RamToHelper };

} // namespace

// One exchange in flight (§17.3). up moves to down's original location, down to up's; the steps
// per kind are
//   PrimaryRam    down P->RAM slack (CUDA), commit; up RAM->P into down's slot, commit; fence
//                 up's RAM slot.
//   HelperRam     down H->RAM slack (x4), commit; up RAM->H into down's bank slot, commit; fence
//                 up's RAM slot.
//   PrimaryHelper down P->RAM slack (CUDA) and up H->staging (x4); commit down; up staging->P
//                 into down's slot, commit (frees up's bank slot and the staging); down RAM->H
//                 into up's bank slot, commit; fence down's RAM slot.
struct ExpertMovement::Exchange {
    enum class Phase : std::uint8_t { CopyDown, CopyUp, CopyDownToBank, Done };

    ExpertExchange plan;
    MoeExpertCodec codec = MoeExpertCodec::F3G32;
    std::size_t bytes    = 0;
    ExpertSlotId up_from, down_from, down_ram, staging;
    Phase phase = Phase::CopyDown;
    // The CUDA copy of the current phase (queued when cuda_queued) and its completion.
    CudaEvent cuda_done{cudaEventDisableTiming};
    bool cuda_queued = false;
    // The x4 copy of the current phase (empty: not queued) and, for PrimaryHelper, the staging
    // copy.
    std::optional<ExpertHelper::BankCopyId> hip_copy;
    std::optional<ExpertHelper::BankCopyId> stage_copy;
    bool staged         = false;
    bool down_committed = false;
    // Recorded on the service stream after a commit freed a P slot; the copy into it waits on it.
    CudaEvent primary_free{cudaEventDisableTiming};
};

// A RAM slot freed by a commit: free once every stream that can read its old mapped address has
// passed the event recorded after the commit.
struct ExpertMovement::Fence {
    ExpertSlotId slot;
    std::array<CudaEvent, 3> events{CudaEvent{cudaEventDisableTiming},
                                    CudaEvent{cudaEventDisableTiming},
                                    CudaEvent{cudaEventDisableTiming}};
};

ExpertMovement::ExpertMovement(const ExpertMovementParams& params,
                               std::span<const std::uint64_t> prior, Resources resources)
    : policy_(params, prior), resources_(std::move(resources)),
      snapshot_(prior.size() * sizeof(std::int64_t)),
      slot_snapshot_(prior.size() * sizeof(std::int32_t)),
      snapshot_locations_(prior.size(), ExpertLocation::Primary), previous_(prior.size(), 0) {
    if (resources_.residency == nullptr || resources_.helper == nullptr ||
        resources_.residency->mutable_directory() == nullptr ||
        resources_.checksums.size() != prior.size() ||
        resources_.route_counts.bytes() != prior.size() * sizeof(std::int64_t) ||
        !resources_.release_ram) {
        throw std::invalid_argument("ExpertMovement: incomplete resources");
    }
    // The x4 copies read and write the RAM pool by DMA from the R9700.
    for (const std::span<std::byte> chunk : resources_.ram_chunks) {
        registrations_.push_back(resources_.helper->register_host(chunk));
    }
}

ExpertMovement::~ExpertMovement() {
    // A sticky CUDA fault is reported by execution; teardown cannot propagate it.
    static_cast<void>(cudaStreamSynchronize(movement_stream_.get()));
    if (!resources_.helper->drain_bulk_copies()) {
        // The R9700 may still copy into or out of the pool: keep its memory and both runtimes'
        // registrations until process exit.
        for (auto& registration : registrations_) {
            [[maybe_unused]] HipHostRegistration* const leaked = registration.release();
        }
        resources_.release_ram();
        std::fprintf(stderr, "expert movement retaining the RAM pool after a failed x4 drain\n");
    }
}

ExpertMovementTelemetry ExpertMovement::take_telemetry() {
    const ExpertDirectory& directory = *resources_.residency->directory();
    ExpertMovementTelemetry out{.gate_open          = gate_open_,
                                .epochs             = stats_.epochs,
                                .commits            = stats_.commits,
                                .dropped            = stats_.dropped,
                                .hysteresis_stops   = stats_.hysteresis_stops,
                                .guarded            = stats_.guarded,
                                .claimed            = stats_.claimed,
                                .gate_closed_epochs = stats_.gate_closed_epochs,
                                .started            = stats_.started,
                                .completed          = stats_.completed,
                                .copies             = stats_.copies,
                                .bytes              = stats_.bytes,
                                .recent_epochs      = std::exchange(recent_epochs_, {}),
                                .locations          = {}};
    out.locations.reserve(static_cast<std::size_t>(directory.records()));
    for (std::int32_t code = 0; code < directory.records(); ++code) {
        out.locations.push_back(static_cast<std::uint8_t>(directory.location(code)));
    }
    return out;
}

void ExpertMovement::restore_epochs(std::vector<ExpertMovementEpoch> epochs) {
    epochs.insert(epochs.end(), recent_epochs_.begin(), recent_epochs_.end());
    recent_epochs_ = std::move(epochs);
}

void ExpertMovement::synchronize() noexcept {
    static_cast<void>(cudaStreamSynchronize(movement_stream_.get()));
}

bool ExpertMovement::idle() const noexcept {
    return exchanges_.empty() && fences_.empty() && !snapshot_pending_;
}

void ExpertMovement::note_round(const RoundSides& sides) {
    ++epoch_rounds_;
    if (sides.helper && sides.valid) {
        busy_r9700_us_ += sides.hip_busy_us;
        busy_5090_us_ += std::max(0.0, sides.replay_us - sides.cuda_wait_us);
    }
}

void ExpertMovement::request(const ExpertExchange& exchange) {
    (exchange.kind == ExpertExchangeKind::PrimaryRam ? gen5_queue_ : x4_queue_).push_back(exchange);
}

ExpertMovement::StartCheck ExpertMovement::check_start(const ExpertExchange& plan) const {
    const ExpertDirectory& directory = *resources_.residency->directory();
    if (plan.up < 0 || plan.down < 0 || plan.up >= directory.records() ||
        plan.down >= directory.records() || plan.up == plan.down || directory.busy(plan.up) ||
        directory.busy(plan.down) || directory.codec(plan.up) != directory.codec(plan.down)) {
        return StartCheck::Invalid;
    }
    ExpertLocation up = ExpertLocation::Ram, down = ExpertLocation::Primary;
    int slack = 1;
    switch (plan.kind) {
    case ExpertExchangeKind::PrimaryRam:
        break;
    case ExpertExchangeKind::HelperRam:
        down = ExpertLocation::Helper;
        break;
    case ExpertExchangeKind::PrimaryHelper:
        up    = ExpertLocation::Helper;
        slack = 2;
        break;
    }
    if (directory.location(plan.up) != up || directory.location(plan.down) != down) {
        return StartCheck::Invalid;
    }
    const auto free =
        std::ranges::count_if(directory.pool(ExpertLocation::Ram, directory.codec(plan.up)),
                              [](const ExpertSlot& slot) { return slot.record < 0 && !slot.busy; });
    if (free >= slack) { return StartCheck::Ready; }
    // Slack returns only as exchanges finish and fences pass; with neither pending it never will.
    return exchanges_.empty() && fences_.empty() ? StartCheck::Invalid : StartCheck::AwaitSlack;
}

void ExpertMovement::start(const ExpertExchange& plan) {
    ExpertDirectory& directory = *resources_.residency->mutable_directory();
    auto exchange              = std::make_unique<Exchange>();
    Exchange& x                = *exchange;
    x.plan                     = plan;
    x.codec                    = directory.codec(plan.up);
    x.bytes                    = record_bytes(x.codec);
    x.up_from                  = directory.slot_of(plan.up);
    x.down_from                = directory.slot_of(plan.down);
    directory.set_busy(plan.up, true);
    directory.set_busy(plan.down, true);
    directory.reserve_occupied(x.down_from, plan.down);
    x.down_ram = directory.reserve(ExpertLocation::Ram, x.codec);
    if (plan.kind == ExpertExchangeKind::PrimaryHelper) {
        x.staging = directory.reserve(ExpertLocation::Ram, x.codec);
    }
    if (x.down_ram.index < 0 ||
        (plan.kind == ExpertExchangeKind::PrimaryHelper && x.staging.index < 0)) {
        throw std::logic_error("ExpertMovement: an exchange started without its slack");
    }
    ++stats_.started[kind_index(plan.kind)];
    exchanges_.push_back(std::move(exchange));
}

void ExpertMovement::verify_ram_copy(std::int32_t code, ExpertSlotId slot) const {
    if (!policy_.params().verify_moves) { return; }
    const ExpertDirectory& directory = *resources_.residency->directory();
    const ExpertSlot& target         = directory.slot(slot);
    const std::span<const std::byte> bytes(target.host, record_bytes(directory.codec(code)));
    if (expert_record_checksum(bytes) != resources_.checksums[static_cast<std::size_t>(code)]) {
        throw ExpertMoveError("expert movement: record " + std::to_string(code) +
                              " arrived in RAM with a wrong checksum");
    }
}

void ExpertMovement::fence_ram(ExpertSlotId slot, cudaStream_t stream) {
    auto fence  = std::make_unique<Fence>();
    fence->slot = slot;
    const std::array<cudaStream_t, 3> readers{stream, resources_.fill_stream,
                                              resources_.copy_stream};
    for (std::size_t i = 0; i < readers.size(); ++i) {
        CUDA_CHECK(cudaEventRecord(fence->events[i].get(), readers[i]));
    }
    fences_.push_back(std::move(fence));
}

void ExpertMovement::poll_epoch(cudaStream_t stream) {
    const ExpertMovementParams& params = policy_.params();
    if (snapshot_pending_) {
        if (!event_complete(snapshot_done_.get())) { return; }
        snapshot_pending_ = false;
        std::vector<std::int64_t> counts(previous_.size());
        std::memcpy(counts.data(), snapshot_.data(), counts.size() * sizeof(std::int64_t));
        std::vector<std::int64_t> epoch(counts.size());
        for (std::size_t code = 0; code < counts.size(); ++code) {
            epoch[code] = counts[code] - previous_[code];
        }
        previous_ = std::move(counts);
        policy_.observe(epoch);
        ExpertMovementEpoch record{.rounds = snapshot_rounds_};
        const auto* slots = static_cast<const std::int32_t*>(slot_snapshot_.data());
        for (std::size_t code = 0; code < epoch.size(); ++code) {
            // P records are never flex-held in helper mode; a flex slot copies an H or RAM record.
            const bool flex         = slots[code] >= 0;
            ExpertServedFrom served = ExpertServedFrom::Primary;
            switch (snapshot_locations_[code]) {
            case ExpertLocation::Primary:
                break;
            case ExpertLocation::Helper:
                served = flex ? ExpertServedFrom::Mirror : ExpertServedFrom::Helper;
                break;
            case ExpertLocation::Ram:
                served = flex ? ExpertServedFrom::TailFlex : ExpertServedFrom::Mapped;
                break;
            }
            record.lookups[static_cast<std::size_t>(served)] +=
                static_cast<std::uint64_t>(epoch[code]);
        }
        for (std::size_t kind = 0; kind < record.exchanges.size(); ++kind) {
            record.exchanges[kind] = stats_.completed[kind] - completed_at_epoch_[kind];
        }
        completed_at_epoch_ = stats_.completed;
        if (params.criticality_gate && busy_5090_us_ > 0.0) {
            gate_open_ = busy_r9700_us_ > busy_5090_us_ * (1.0 + params.criticality_margin);
        }
        busy_5090_us_ = busy_r9700_us_ = 0.0;
        const ExpertMovementPlan plan  = policy_.plan(*resources_.residency->directory(),
                                                      !params.criticality_gate || gate_open_);
        gen5_queue_.assign(plan.gen5.begin(), plan.gen5.end());
        x4_queue_.assign(plan.x4.begin(), plan.x4.end());
        ++stats_.epochs;
        stats_.hysteresis_stops += plan.hysteresis_stops;
        stats_.guarded += plan.guarded;
        stats_.claimed += plan.claimed;
        if (plan.gate_closed) { ++stats_.gate_closed_epochs; }
        record.gate_open = !plan.gate_closed;
        if (resources_.record_epochs) { recent_epochs_.push_back(record); }
        return;
    }
    if (epoch_rounds_ < params.epoch_rounds) { return; }
    snapshot_rounds_ = static_cast<std::uint64_t>(epoch_rounds_);
    epoch_rounds_    = 0;
    // This service's commits come after these copies on the stream, so slot_index and the
    // directory both describe the boundary before them.
    const ExpertDirectory& directory = *resources_.residency->directory();
    for (std::int32_t code = 0; code < directory.records(); ++code) {
        snapshot_locations_[static_cast<std::size_t>(code)] = directory.location(code);
    }
    const Tensor& slot_index = resources_.residency->cache().slot_index;
    if (slot_index.bytes() != slot_snapshot_.size()) {
        throw std::logic_error("ExpertMovement: slot_index does not hold one entry per record");
    }
    CUDA_CHECK(cudaMemcpyAsync(slot_snapshot_.data(), slot_index.data, slot_index.bytes(),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(snapshot_.data(), resources_.route_counts.data,
                               resources_.route_counts.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(snapshot_done_.get(), stream));
    snapshot_pending_ = true;
}

void ExpertMovement::start_planned() {
    const ExpertMovementParams& params = policy_.params();
    const auto in_flight               = [this](bool gen5) {
        return std::ranges::count_if(exchanges_, [gen5](const auto& x) {
            return (x->plan.kind == ExpertExchangeKind::PrimaryRam) == gen5;
        });
    };
    for (const bool gen5 : {true, false}) {
        std::deque<ExpertExchange>& queue = gen5 ? gen5_queue_ : x4_queue_;
        std::int32_t starts               = gen5 ? params.gen5_starts : params.x4_starts;
        const std::int32_t limit          = gen5 ? params.gen5_in_flight : params.x4_in_flight;
        while (starts > 0 && !queue.empty() && in_flight(gen5) < limit) {
            const ExpertExchange plan = queue.front();
            queue.pop_front();
            const StartCheck check = check_start(plan);
            if (check == StartCheck::AwaitSlack) {
                // Slack waiting for its fences frees up within boundaries: keep the queue.
                queue.push_front(plan);
                break;
            }
            if (check == StartCheck::Invalid) {
                ++stats_.dropped;
                continue;
            }
            start(plan);
            --starts;
        }
    }
}

bool ExpertMovement::service(cudaStream_t stream) {
    ExpertDirectory& directory         = *resources_.residency->mutable_directory();
    ExpertHelper& helper               = *resources_.helper;
    const ExpertMovementParams& params = policy_.params();
    poll_epoch(stream);

    // Freed RAM slots whose readers have passed return to the free list.
    std::erase_if(fences_, [&](const std::unique_ptr<Fence>& fence) {
        for (const CudaEvent& event : fence->events) {
            if (!event_complete(event.get())) { return false; }
        }
        if (params.poison_freed) {
            std::memset(directory.slot(fence->slot).host, 0xFF, record_bytes(fence->slot.codec));
        }
        directory.release(fence->slot);
        return true;
    });

    // Completed copies become commits; each runs its continuation after the batch commits.
    struct Commit {
        Exchange* exchange;
        std::int32_t code;
        ExpertSlotId from, to;
        cudaEvent_t wait = nullptr;                         // a CUDA copy the commit follows (H3)
        std::optional<ExpertHelper::BankCopyId> bank_after; // a ToBank copy the entry follows (H3)
        std::function<void()> then;
    };

    std::vector<Commit> commits;
    const auto x4_room   = [&] { return helper.bulk_copies_in_flight() < params.x4_in_flight; };
    const auto cuda_copy = [&](Exchange& x, void* destination, const void* source,
                               cudaMemcpyKind kind, Edge edge) {
        CUDA_CHECK(cudaMemcpyAsync(destination, source, x.bytes, kind, movement_stream_.get()));
        CUDA_CHECK(cudaEventRecord(x.cuda_done.get(), movement_stream_.get()));
        x.cuda_queued = true;
        ++stats_.copies[static_cast<std::size_t>(edge)];
        stats_.bytes[static_cast<std::size_t>(edge)] += static_cast<std::int64_t>(x.bytes);
    };
    const auto cuda_finished = [](Exchange& x) {
        if (!x.cuda_queued || !event_complete(x.cuda_done.get())) { return false; }
        x.cuda_queued = false;
        return true;
    };
    const auto bank_copy = [&](ExpertHelper::BankCopy direction, std::uint64_t bank, void* host,
                               std::size_t bytes, Edge edge) {
        ++stats_.copies[static_cast<std::size_t>(edge)];
        stats_.bytes[static_cast<std::size_t>(edge)] += static_cast<std::int64_t>(bytes);
        return helper.begin_bank_copy(direction, bank, host, bytes);
    };
    // The copy of up into down's freed P slot, after the commit that freed it.
    const auto copy_into_primary = [&](Exchange& x, const ExpertSlot& source) {
        CUDA_CHECK(cudaStreamWaitEvent(movement_stream_.get(), x.primary_free.get(), 0));
        void* const slot = device_pointer(directory.slot(x.down_from).address);
        if (params.poison_freed) {
            CUDA_CHECK(cudaMemsetAsync(slot, 0xFF, x.bytes, movement_stream_.get()));
        }
        cuda_copy(x, slot, source.host, cudaMemcpyHostToDevice, Edge::RamToPrimary);
    };
    const auto finish = [&](Exchange& x) {
        directory.set_busy(x.plan.up, false);
        directory.set_busy(x.plan.down, false);
        ++stats_.completed[kind_index(x.plan.kind)];
        x.phase = Exchange::Phase::Done;
    };

    for (const std::unique_ptr<Exchange>& owned : exchanges_) {
        Exchange& x = *owned;
        switch (x.plan.kind) {
        case ExpertExchangeKind::PrimaryRam:
            if (x.phase == Exchange::Phase::CopyDown) {
                if (!x.cuda_queued && !x.down_committed) {
                    cuda_copy(x, directory.slot(x.down_ram).host,
                              device_pointer(directory.slot(x.down_from).address),
                              cudaMemcpyDeviceToHost, Edge::PrimaryToRam);
                } else if (cuda_finished(x)) {
                    verify_ram_copy(x.plan.down, x.down_ram);
                    commits.push_back({&x, x.plan.down, x.down_from, x.down_ram, nullptr,
                                       std::nullopt, [&, ptr = &x] {
                                           CUDA_CHECK(
                                               cudaEventRecord(ptr->primary_free.get(), stream));
                                           copy_into_primary(*ptr, directory.slot(ptr->up_from));
                                           ptr->phase = Exchange::Phase::CopyUp;
                                       }});
                }
            } else if (x.phase == Exchange::Phase::CopyUp && cuda_finished(x)) {
                commits.push_back({&x, x.plan.up, x.up_from, x.down_from, x.cuda_done.get(),
                                   std::nullopt, [&, ptr = &x] {
                                       fence_ram(ptr->up_from, stream);
                                       directory.release(ptr->down_from);
                                       directory.release(ptr->down_ram);
                                       finish(*ptr);
                                   }});
            }
            break;
        case ExpertExchangeKind::HelperRam:
            if (x.phase == Exchange::Phase::CopyDown) {
                if (!x.hip_copy) {
                    if (x4_room()) {
                        x.hip_copy = bank_copy(
                            ExpertHelper::BankCopy::ToHost, directory.slot(x.down_from).address,
                            directory.slot(x.down_ram).host, x.bytes, Edge::HelperToRam);
                    }
                } else if (helper.bank_copy_done(*x.hip_copy)) {
                    x.hip_copy.reset();
                    verify_ram_copy(x.plan.down, x.down_ram);
                    commits.push_back({&x, x.plan.down, x.down_from, x.down_ram, nullptr,
                                       std::nullopt,
                                       [ptr = &x] { ptr->phase = Exchange::Phase::CopyUp; }});
                }
            } else if (x.phase == Exchange::Phase::CopyUp) {
                if (!x.hip_copy) {
                    if (x4_room()) {
                        x.hip_copy = bank_copy(
                            ExpertHelper::BankCopy::ToBank, directory.slot(x.down_from).address,
                            directory.slot(x.up_from).host, x.bytes, Edge::RamToHelper);
                    }
                } else if (helper.bank_copy_done(*x.hip_copy)) {
                    const auto copy = std::exchange(x.hip_copy, std::nullopt);
                    commits.push_back(
                        {&x, x.plan.up, x.up_from, x.down_from, nullptr, copy, [&, ptr = &x] {
                             fence_ram(ptr->up_from, stream);
                             directory.release(ptr->down_from);
                             directory.release(ptr->down_ram);
                             finish(*ptr);
                         }});
                }
            }
            break;
        case ExpertExchangeKind::PrimaryHelper:
            if (x.phase == Exchange::Phase::CopyDown) {
                if (!x.down_committed) {
                    if (!x.cuda_queued) {
                        cuda_copy(x, directory.slot(x.down_ram).host,
                                  device_pointer(directory.slot(x.down_from).address),
                                  cudaMemcpyDeviceToHost, Edge::PrimaryToRam);
                    } else if (cuda_finished(x)) {
                        verify_ram_copy(x.plan.down, x.down_ram);
                        commits.push_back(
                            {&x, x.plan.down, x.down_from, x.down_ram, nullptr, std::nullopt,
                             [&, ptr = &x] {
                                 CUDA_CHECK(cudaEventRecord(ptr->primary_free.get(), stream));
                                 ptr->down_committed = true;
                             }});
                    }
                }
                if (!x.staged) {
                    if (!x.stage_copy) {
                        if (x4_room()) {
                            x.stage_copy = bank_copy(
                                ExpertHelper::BankCopy::ToHost, directory.slot(x.up_from).address,
                                directory.slot(x.staging).host, x.bytes, Edge::HelperToRam);
                        }
                    } else if (helper.bank_copy_done(*x.stage_copy)) {
                        x.stage_copy.reset();
                        verify_ram_copy(x.plan.up, x.staging);
                        x.staged = true;
                    }
                }
                if (x.down_committed && x.staged && !x.cuda_queued) {
                    copy_into_primary(x, directory.slot(x.staging));
                    x.phase = Exchange::Phase::CopyUp;
                }
            } else if (x.phase == Exchange::Phase::CopyUp && cuda_finished(x)) {
                commits.push_back({&x, x.plan.up, x.up_from, x.down_from, x.cuda_done.get(),
                                   std::nullopt, [&, ptr = &x] {
                                       // Only the exchange's own completed copy read the staging.
                                       directory.release(ptr->staging);
                                       ptr->phase = Exchange::Phase::CopyDownToBank;
                                   }});
            } else if (x.phase == Exchange::Phase::CopyDownToBank) {
                if (!x.hip_copy) {
                    if (x4_room()) {
                        x.hip_copy = bank_copy(
                            ExpertHelper::BankCopy::ToBank, directory.slot(x.up_from).address,
                            directory.slot(x.down_ram).host, x.bytes, Edge::RamToHelper);
                    }
                } else if (helper.bank_copy_done(*x.hip_copy)) {
                    const auto copy = std::exchange(x.hip_copy, std::nullopt);
                    commits.push_back(
                        {&x, x.plan.down, x.down_ram, x.up_from, nullptr, copy, [&, ptr = &x] {
                             fence_ram(ptr->down_ram, stream);
                             directory.release(ptr->down_from);
                             directory.release(ptr->up_from);
                             finish(*ptr);
                         }});
                }
            }
            break;
        }
    }

    // One commit batch: the host pre-state check builds every entry, the device commits them and
    // reports synchronously (N5), then the bank entries are queued before the next round.
    for (std::size_t first = 0; first < commits.size(); first += ExpertResidency::kMaxCommits) {
        const std::size_t last = std::min(commits.size(), first + ExpertResidency::kMaxCommits);
        std::vector<ExpertCommitEntry> entries;
        for (std::size_t i = first; i < last; ++i) {
            Commit& commit = commits[i];
            if (commit.wait != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(stream, commit.wait, 0)); }
            entries.push_back(directory.commit(commit.code, commit.from, commit.to));
        }
        resources_.residency->commit_moves(entries, stream);
        for (std::size_t i = first; i < last; ++i) {
            Commit& commit = commits[i];
            if (commit.from.location == ExpertLocation::Helper) {
                helper.write_bank_entry(commit.code, 0, std::nullopt);
            }
            if (commit.to.location == ExpertLocation::Helper) {
                helper.write_bank_entry(
                    commit.code,
                    directory.slot(commit.to).address |
                        static_cast<std::uint64_t>(directory.codec(commit.code)),
                    commit.bank_after);
            }
            policy_.note_moved(commit.code);
            ++stats_.commits;
            commit.then();
        }
    }
    std::erase_if(exchanges_, [](const std::unique_ptr<Exchange>& x) {
        return x->phase == Exchange::Phase::Done;
    });
    start_planned();
    // A queue whose starts are disabled never drains; it is not outstanding work.
    return !idle() || (params.gen5_starts > 0 && !gen5_queue_.empty()) ||
           (params.x4_starts > 0 && !x4_queue_.empty());
}

} // namespace ninfer::targets::qwen3_8_flash_next
