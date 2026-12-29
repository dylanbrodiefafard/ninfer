#include "targets/qwen4/impl/runtime/expert_movement.h"

#include "core/expert_record_checksum.h"
#include "targets/qwen4/impl/runtime/expert_helper_placement.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {

static_assert(kExpertCodecs == 2, "ExpertMovementEpoch holds the RAM lookups of two codecs");

using ops::MoeExpertCodec;

std::size_t record_bytes(MoeExpertCodec codec) {
    return static_cast<std::size_t>(expert_record_bytes(codec));
}

std::size_t kind_index(ExpertExchangeKind kind) { return static_cast<std::size_t>(kind); }

std::size_t edge_index(ExpertMoveEdge edge) { return static_cast<std::size_t>(edge); }

} // namespace

// One exchange in flight (§17.3). up moves to down's original location, down to up's; the steps
// per kind are
//   PrimaryRam    down P->RAM slack (Gen5), commit; up RAM->P into down's slot, commit; fence
//                 up's RAM slot.
//   HelperRam     down H->RAM slack (x4), commit; up RAM->H into down's bank slot, commit; fence
//                 up's RAM slot.
//   PrimaryHelper down P->RAM slack (Gen5) and up H->staging (x4); commit down; up staging->P
//                 into down's slot, commit (frees up's bank slot and the staging); down RAM->H
//                 into up's bank slot, commit; fence down's RAM slot.
struct ExpertMovement::Exchange {
    enum class Phase : std::uint8_t { CopyDown, CopyUp, CopyDownToBank, Done };

    ExpertExchange plan;
    MoeExpertCodec codec = MoeExpertCodec::F3G32;
    std::size_t bytes    = 0;
    ExpertSlotId up_from, down_from, down_ram, staging;
    Phase phase = Phase::CopyDown;
    // The Gen5 copy and the x4 copy of the current phase, and PrimaryHelper's staging copy.
    std::optional<Ticket> cuda_copy;
    std::optional<Ticket> hip_copy;
    std::optional<Ticket> stage_copy;
    bool staged         = false;
    bool down_committed = false;
};

ExpertMovement::ExpertMovement(const ExpertMovementParams& params,
                               std::span<const std::uint64_t> prior, Resources resources)
    : policy_(params, prior), resources_(std::move(resources)),
      snapshot_locations_(prior.size(), ExpertLocation::Primary), previous_(prior.size(), 0) {
    if (resources_.directory == nullptr || !resources_.device ||
        resources_.checksums.size() != prior.size() ||
        static_cast<std::size_t>(resources_.directory->records()) != prior.size()) {
        throw std::invalid_argument("ExpertMovement: incomplete resources");
    }
}

ExpertMovement::~ExpertMovement() = default;

ExpertMovementTelemetry ExpertMovement::take_telemetry() {
    const ExpertDirectory& directory = *resources_.directory;
    ExpertMovementTelemetry out{.gate_open          = gate_open_,
                                .epochs             = stats_.epochs,
                                .commits            = stats_.commits,
                                .dropped            = stats_.dropped,
                                .hysteresis_stops   = stats_.hysteresis_stops,
                                .cost_stops         = stats_.cost_stops,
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

void ExpertMovement::synchronize() noexcept { resources_.device->synchronize(); }

bool ExpertMovement::idle() const noexcept {
    return exchanges_.empty() && fences_.empty() && !snapshot_;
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
    const ExpertDirectory& directory = *resources_.directory;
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
    ExpertDirectory& directory = *resources_.directory;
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
    const ExpertDirectory& directory = *resources_.directory;
    const ExpertSlot& target         = directory.slot(slot);
    const std::span<const std::byte> bytes(target.host, record_bytes(directory.codec(code)));
    if (expert_record_checksum(bytes) != resources_.checksums[static_cast<std::size_t>(code)]) {
        throw ExpertMoveError("expert movement: record " + std::to_string(code) +
                              " arrived in RAM with a wrong checksum");
    }
}

void ExpertMovement::fence_ram(ExpertSlotId slot, cudaStream_t stream) {
    fences_.push_back({.slot = slot, .ticket = resources_.device->fence_host_readers(stream)});
}

void ExpertMovement::poll_epoch(cudaStream_t stream) {
    const ExpertMovementParams& params = policy_.params();
    ExpertMovementDevice& device       = *resources_.device;
    if (snapshot_) {
        const Ticket ticket = *snapshot_;
        if (!device.done(ticket)) { return; }
        snapshot_.reset();
        device.retire(ticket);
        const std::span<const std::int64_t> counts = device.snapshot_counts();
        const std::span<const std::int32_t> slots  = device.snapshot_slots();
        if (counts.size() != previous_.size() || slots.size() != previous_.size()) {
            throw std::logic_error("ExpertMovement: a snapshot does not hold one entry per record");
        }
        std::vector<std::int64_t> epoch(counts.size());
        for (std::size_t code = 0; code < counts.size(); ++code) {
            epoch[code] = counts[code] - previous_[code];
        }
        previous_.assign(counts.begin(), counts.end());
        ExpertRamLookups ram;
        for (std::size_t code = 0; code < epoch.size(); ++code) {
            if (snapshot_locations_[code] != ExpertLocation::Ram) { continue; }
            const auto codec = static_cast<std::size_t>(
                resources_.directory->codec(static_cast<std::int32_t>(code)));
            (slots[code] >= 0 ? ram.flex : ram.mapped)[codec] += epoch[code];
        }
        policy_.observe(epoch, ram);
        ExpertMovementEpoch record{.rounds = snapshot_rounds_};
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
        const ExpertMovementPlan plan =
            policy_.plan(*resources_.directory, !params.criticality_gate || gate_open_);
        gen5_queue_.assign(plan.gen5.begin(), plan.gen5.end());
        x4_queue_.assign(plan.x4.begin(), plan.x4.end());
        ++stats_.epochs;
        stats_.hysteresis_stops += plan.hysteresis_stops;
        stats_.cost_stops += plan.cost_stops;
        stats_.guarded += plan.guarded;
        stats_.claimed += plan.claimed;
        if (plan.gate_closed) { ++stats_.gate_closed_epochs; }
        record.gate_open  = !plan.gate_closed;
        record.cost_stops = plan.cost_stops;
        for (std::size_t codec = 0; codec < kExpertCodecs; ++codec) {
            record.ram_flex[codec]   = policy_.ram_flex_lookups(codec);
            record.ram_mapped[codec] = policy_.ram_mapped_lookups(codec);
        }
        if (resources_.record_epochs) { recent_epochs_.push_back(record); }
        return;
    }
    if (epoch_rounds_ < params.epoch_rounds) { return; }
    snapshot_rounds_ = static_cast<std::uint64_t>(epoch_rounds_);
    epoch_rounds_    = 0;
    // This service's commits come after the snapshot on the stream, so slot_index and the
    // directory both describe the boundary before them.
    const ExpertDirectory& directory = *resources_.directory;
    for (std::int32_t code = 0; code < directory.records(); ++code) {
        snapshot_locations_[static_cast<std::size_t>(code)] = directory.location(code);
    }
    snapshot_ = device.snapshot(stream);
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
    ExpertDirectory& directory         = *resources_.directory;
    ExpertMovementDevice& device       = *resources_.device;
    const ExpertMovementParams& params = policy_.params();
    poll_epoch(stream);

    // Freed RAM slots whose readers have passed return to the free list.
    std::erase_if(fences_, [&](const Fence& fence) {
        if (!device.done(fence.ticket)) { return false; }
        device.retire(fence.ticket);
        if (params.poison_freed) {
            std::memset(directory.slot(fence.slot).host, 0xFF, record_bytes(fence.slot.codec));
        }
        directory.release(fence.slot);
        return true;
    });

    // Completed copies become commits; each runs its continuation after the batch commits.
    struct Commit {
        Exchange* exchange;
        std::int32_t code;
        ExpertSlotId from, to;
        std::optional<Ticket> after;      // a RamToPrimary copy the commit follows (H3)
        std::optional<Ticket> bank_after; // a RamToHelper copy the bank entry follows (H3)
        std::function<void()> then;
    };

    std::vector<Commit> commits;
    const auto x4_room    = [&] { return device.x4_copies_in_flight() < params.x4_in_flight; };
    const auto queue_copy = [&](ExpertMoveEdge edge, ExpertSlotId from, ExpertSlotId to,
                                std::size_t bytes) {
        ++stats_.copies[edge_index(edge)];
        stats_.bytes[edge_index(edge)] += static_cast<std::int64_t>(bytes);
        return device.copy(edge, directory.slot(from), directory.slot(to), bytes);
    };
    // Whether the copy has completed. A done copy keeps its ticket: the caller retires it or
    // hands it to the commit that follows it.
    const auto finished = [&](const std::optional<Ticket>& copy) {
        return copy && device.done(*copy);
    };
    // The copy of up into down's freed P slot, after the commit that freed it.
    const auto copy_into_primary = [&](Exchange& x, ExpertSlotId source) {
        x.cuda_copy = queue_copy(ExpertMoveEdge::RamToPrimary, source, x.down_from, x.bytes);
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
                if (!x.cuda_copy) {
                    x.cuda_copy =
                        queue_copy(ExpertMoveEdge::PrimaryToRam, x.down_from, x.down_ram, x.bytes);
                } else if (finished(x.cuda_copy)) {
                    device.retire(*std::exchange(x.cuda_copy, std::nullopt));
                    verify_ram_copy(x.plan.down, x.down_ram);
                    commits.push_back({&x, x.plan.down, x.down_from, x.down_ram, std::nullopt,
                                       std::nullopt, [&, ptr = &x] {
                                           copy_into_primary(*ptr, ptr->up_from);
                                           ptr->phase = Exchange::Phase::CopyUp;
                                       }});
                }
            } else if (x.phase == Exchange::Phase::CopyUp && finished(x.cuda_copy)) {
                commits.push_back({&x, x.plan.up, x.up_from, x.down_from,
                                   std::exchange(x.cuda_copy, std::nullopt), std::nullopt,
                                   [&, ptr = &x] {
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
                        x.hip_copy = queue_copy(ExpertMoveEdge::HelperToRam, x.down_from,
                                                x.down_ram, x.bytes);
                    }
                } else if (finished(x.hip_copy)) {
                    device.retire(*std::exchange(x.hip_copy, std::nullopt));
                    verify_ram_copy(x.plan.down, x.down_ram);
                    commits.push_back({&x, x.plan.down, x.down_from, x.down_ram, std::nullopt,
                                       std::nullopt,
                                       [ptr = &x] { ptr->phase = Exchange::Phase::CopyUp; }});
                }
            } else if (x.phase == Exchange::Phase::CopyUp) {
                if (!x.hip_copy) {
                    if (x4_room()) {
                        x.hip_copy = queue_copy(ExpertMoveEdge::RamToHelper, x.up_from, x.down_from,
                                                x.bytes);
                    }
                } else if (finished(x.hip_copy)) {
                    commits.push_back({&x, x.plan.up, x.up_from, x.down_from, std::nullopt,
                                       std::exchange(x.hip_copy, std::nullopt), [&, ptr = &x] {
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
                    if (!x.cuda_copy) {
                        x.cuda_copy = queue_copy(ExpertMoveEdge::PrimaryToRam, x.down_from,
                                                 x.down_ram, x.bytes);
                    } else if (finished(x.cuda_copy)) {
                        device.retire(*std::exchange(x.cuda_copy, std::nullopt));
                        verify_ram_copy(x.plan.down, x.down_ram);
                        commits.push_back({&x, x.plan.down, x.down_from, x.down_ram, std::nullopt,
                                           std::nullopt,
                                           [ptr = &x] { ptr->down_committed = true; }});
                    }
                }
                if (!x.staged) {
                    if (!x.stage_copy) {
                        if (x4_room()) {
                            x.stage_copy = queue_copy(ExpertMoveEdge::HelperToRam, x.up_from,
                                                      x.staging, x.bytes);
                        }
                    } else if (finished(x.stage_copy)) {
                        device.retire(*std::exchange(x.stage_copy, std::nullopt));
                        verify_ram_copy(x.plan.up, x.staging);
                        x.staged = true;
                    }
                }
                if (x.down_committed && x.staged) {
                    copy_into_primary(x, x.staging);
                    x.phase = Exchange::Phase::CopyUp;
                }
            } else if (x.phase == Exchange::Phase::CopyUp && finished(x.cuda_copy)) {
                commits.push_back({&x, x.plan.up, x.up_from, x.down_from,
                                   std::exchange(x.cuda_copy, std::nullopt), std::nullopt,
                                   [&, ptr = &x] {
                                       // Only the exchange's own completed copy read the staging.
                                       directory.release(ptr->staging);
                                       ptr->phase = Exchange::Phase::CopyDownToBank;
                                   }});
            } else if (x.phase == Exchange::Phase::CopyDownToBank) {
                if (!x.hip_copy) {
                    if (x4_room()) {
                        x.hip_copy =
                            queue_copy(ExpertMoveEdge::RamToHelper, x.down_ram, x.up_from, x.bytes);
                    }
                } else if (finished(x.hip_copy)) {
                    commits.push_back({&x, x.plan.down, x.down_ram, x.up_from, std::nullopt,
                                       std::exchange(x.hip_copy, std::nullopt), [&, ptr = &x] {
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
    for (std::size_t first = 0; first < commits.size();
         first += ExpertMovementDevice::kMaxCommitEntries) {
        const std::size_t last =
            std::min(commits.size(), first + ExpertMovementDevice::kMaxCommitEntries);
        std::vector<ExpertCommitEntry> entries;
        std::vector<Ticket> after;
        for (std::size_t i = first; i < last; ++i) {
            const Commit& commit = commits[i];
            if (commit.after) { after.push_back(*commit.after); }
            entries.push_back(directory.commit(commit.code, commit.from, commit.to));
        }
        device.commit(entries, after, stream);
        for (std::size_t i = first; i < last; ++i) {
            Commit& commit = commits[i];
            if (commit.from.location == ExpertLocation::Helper) {
                device.write_bank_entry(commit.code, 0, std::nullopt);
            }
            if (commit.to.location == ExpertLocation::Helper) {
                device.write_bank_entry(
                    commit.code,
                    directory.slot(commit.to).address |
                        static_cast<std::uint64_t>(directory.codec(commit.code)),
                    commit.bank_after);
            }
            if (commit.after) { device.retire(*commit.after); }
            if (commit.bank_after) { device.retire(*commit.bank_after); }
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

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
