#pragma once

#include "ninfer/ops/iq_expert_partition.h"
#include "runtime/expert_offload/expert_device_movement.h"
#include "targets/deepseek_v4_1_flash/impl/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

using PairSide                   = runtime::expert_offload::ExpertDeviceSide;
inline constexpr auto kPairSides = std::size_t{3};
using PairLayerBusyNs            = std::array<std::array<double, kPairSides>, kLayers>;

struct PairFirstPacket {
    // Expected fractions of a marginal hit that respectively create and remove a packet,
    // estimated at C1 and weighted by that shape's share of the epoch.
    double create_fraction = 0;
    double remove_fraction = 0;
};

struct PairPacketModel {
    std::array<std::array<PairFirstPacket, kPairSides>, kLayers> layers{};
    // The role-local C1 first-packet residual in ns. Use the startup coefficient if absent.
    std::array<std::optional<double>, kPairSides> fixed_ns{};
};

struct PairRecord {
    PairSide owner;
    std::array<std::uint64_t, kPairSides> addresses; // Fixed copies only (not KV-backed mirrors).
    bool flex;
};

struct PairExchange {
    std::size_t first, second;
    friend bool operator==(const PairExchange&, const PairExchange&) = default;
};

struct PairMirrorRefill {
    std::size_t from, victim;
    PairSide destination;
    friend bool operator==(const PairMirrorRefill&, const PairMirrorRefill&) = default;
};

// A single common distinct-route history drives all three mechanisms. Timing describes the
// last complete measured epoch; a missing epoch never authorizes new durable movement.
class PairBalance {
public:
    explicit PairBalance(std::span<const std::uint64_t> prior, double half_life_lookups);

    void observe(std::span<const std::int64_t> counts, const PairLayerBusyNs& busy_ns,
                 std::uint64_t measured_rounds, std::uint64_t routes_rounds,
                 const PairPacketModel& packets = {});

    [[nodiscard]] std::optional<PairExchange> exchange(std::span<const PairRecord> records,
                                                       std::span<const ops::IqPairRoundCost> costs,
                                                       bool allow_cold) const;
    [[nodiscard]] double exchange_gain(PairExchange plan, std::span<const PairRecord> records,
                                       std::span<const ops::IqPairRoundCost> costs) const;
    [[nodiscard]] std::optional<PairMirrorRefill> mirror(std::span<const PairRecord> records) const;
    [[nodiscard]] bool worth_refill(PairMirrorRefill plan,
                                    std::span<const PairRecord> records) const;
    void published(PairExchange plan);

    [[nodiscard]] std::span<const double> scores() const noexcept { return scores_; }

private:
    std::vector<std::int64_t> counts_;
    std::vector<double> scores_;
    std::vector<double> cooldown_until_;
    double half_life_lookups_;
    double volume_ = 0;
    PairLayerBusyNs busy_ns_{};
    PairPacketModel packets_{};
    std::array<double, kLayers> hits_per_score_{};
};

} // namespace ninfer::targets::deepseek_v4_1_flash
