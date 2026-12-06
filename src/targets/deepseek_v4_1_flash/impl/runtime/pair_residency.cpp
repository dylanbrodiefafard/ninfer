#include "targets/deepseek_v4_1_flash/impl/runtime/pair_residency.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {
namespace eo = runtime::expert_offload;

std::size_t side_index(PairSide side) noexcept { return static_cast<std::size_t>(side); }

eo::ExpertRecordClass class_of(std::size_t code) {
    return expert_record_class(static_cast<std::int32_t>(code / kExperts));
}
} // namespace

PairResidency::PairResidency(std::span<const std::uint64_t> prior, double half_life_lookups,
                             std::array<std::uint64_t, kPairSides> spare_bases,
                             std::span<const ops::IqPairRoundCost> costs)
    : balance_(prior, half_life_lookups) {
    if (costs.size() != costs_.size() || std::ranges::find(spare_bases, 0) != spare_bases.end()) {
        throw std::invalid_argument("IQ pair residency: missing cost or spare slots");
    }
    std::ranges::copy(costs, costs_.begin());
    const auto sizes = ExpertPlacement::pair_class_bytes();
    for (std::size_t side = 0; side < kPairSides; ++side) {
        auto address = spare_bases[side];
        for (auto bytes : sizes) {
            spares_[side].push_back(address);
            address += bytes;
        }
    }
}

void PairResidency::observe(std::span<const std::int64_t> counts, const PairLayerBusyNs& busy_ns,
                            std::uint64_t measured_rounds, std::uint64_t routes_rounds,
                            const PairPacketModel& packets) {
    balance_.observe(counts, busy_ns, measured_rounds, routes_rounds, packets);
    search_.fill(true);
}

eo::ExpertDeviceRecordCopy PairResidency::copy(const PairRecord& record, std::size_t code,
                                               PairSide destination) const {
    const auto record_class = class_of(code);
    const auto c            = eo::index_of(record_class);
    const auto format       = expert_codecs(static_cast<std::int32_t>(code / kExperts));
    return {.record       = code,
            .record_class = record_class,
            .source       = record.owner,
            .destination  = destination,
            .from         = record.addresses[side_index(record.owner)],
            .to           = spares_[side_index(destination)][c],
            .bytes        = static_cast<std::size_t>(ops::iq_expert_record_bytes(format))};
}

void PairResidency::commit(PairResidencyIo& io) {
    auto next = io.snapshot();
    if (const auto* swap = std::get_if<PairExchange>(&plan_)) {
        if (balance_.exchange_gain(*swap, next, costs_) <= 0) { return; }
        const auto [a, b] = *swap;
        const auto first  = copy(next[a], a, next[b].owner);
        const auto second = copy(next[b], b, next[a].owner);
        const auto moved  = [&](const eo::ExpertDeviceRecordCopy& leg) {
            auto& record                                  = next[leg.record];
            record.owner                                  = leg.destination;
            record.addresses[side_index(leg.source)]      = 0;
            record.addresses[side_index(leg.destination)] = leg.to;
        };
        moved(first);
        moved(second);
        io.publish(std::move(next));
        const auto c                          = eo::index_of(first.record_class);
        spares_[side_index(first.source)][c]  = first.from;
        spares_[side_index(second.source)][c] = second.from;
        balance_.published(*swap);
        // The measured branch baseline was for the previous assignment. Do not compound
        // several predicted improvements against the same measured imbalance.
        search_.fill(false);
    } else {
        const auto refill = std::get<PairMirrorRefill>(plan_);
        if (!balance_.worth_refill(refill, next)) { return; }
        const auto [from, victim, destination] = refill;
        const auto leg                         = copy(next[from], from, destination);
        const auto dest                        = side_index(destination);
        next[from].addresses[dest]             = leg.to;
        const auto retired                     = std::exchange(next[victim].addresses[dest], 0);
        io.publish(std::move(next));
        spares_[dest][eo::index_of(leg.record_class)] = retired;
        search_.fill(false);
    }
}

bool PairResidency::service(PairResidencyIo& io, Boundary boundary, bool credit) {
    check_failure();
    try {
        const bool idle    = boundary == Boundary::Idle;
        using Verification = eo::ExpertDeviceMovement::Verification;
        if (!idle) { pause(io, Pause::Decode); }
        if (!mover_.active()) {
            const auto phase = static_cast<std::size_t>(boundary);
            if (!credit || !search_[phase]) { return false; }
            auto records = io.snapshot();
            if (const auto swap = balance_.exchange(records, costs_, idle)) {
                const auto [a, b] = *swap;
                const std::array legs{copy(records[a], a, records[b].owner),
                                      copy(records[b], b, records[a].owner)};
                mover_.start(legs,
                             idle ? Verification::DestinationReadback : Verification::StagedSource);
                plan_      = *swap;
                idle_only_ = idle;
            } else if (const auto refill = idle ? balance_.mirror(records) : std::nullopt) {
                const auto leg = copy(records[refill->from], refill->from, refill->destination);
                mover_.start(std::span(&leg, 1), Verification::DestinationReadback);
                plan_      = *refill;
                idle_only_ = true;
            } else {
                search_[phase] = false;
                return false;
            }
        }
        mover_.service(io, credit);
        if (!mover_.ready()) { return true; }
        commit(io);
        mover_.cancel(io);
        plan_ = std::monostate{};
        return false;
    } catch (...) {
        failure_ = std::current_exception();
        throw;
    }
}

void PairResidency::pause(PairResidencyIo& io, Pause phase) {
    check_failure();
    if (mover_.active() && (idle_only_ || phase == Pause::Prefill)) {
        mover_.cancel(io);
        plan_ = std::monostate{};
    }
}

void PairResidency::check_failure() const {
    if (failure_) { std::rethrow_exception(failure_); }
    mover_.check_failure();
}

} // namespace ninfer::targets::deepseek_v4_1_flash
