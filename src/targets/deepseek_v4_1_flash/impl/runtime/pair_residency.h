#pragma once

#include "targets/deepseek_v4_1_flash/impl/runtime/pair_balance.h"

#include <array>
#include <exception>
#include <variant>

namespace ninfer::targets::deepseek_v4_1_flash {

class PairResidencyIo : public runtime::expert_offload::ExpertDeviceMoveIo {
public:
    // Only the inference worker reads or changes the snapshot. Flex addresses are not fixed
    // slots; this read annotates which records currently have a KV-backed copy.
    [[nodiscard]] virtual std::vector<PairRecord> snapshot() const = 0;
    // On return every table is visible in its consuming stream. Throws on any failed write.
    virtual void publish(std::vector<PairRecord> next) = 0;
};

class PairResidency {
public:
    enum class Boundary { Decode, Idle };
    enum class Pause { Decode, Prefill };

    PairResidency(std::span<const std::uint64_t> prior, double half_life_lookups,
                  std::array<std::uint64_t, kPairSides> spare_bases,
                  std::span<const ops::IqPairRoundCost> costs);

    void observe(std::span<const std::int64_t> counts, const PairLayerBusyNs& busy_ns,
                 std::uint64_t measured_rounds, std::uint64_t routes_rounds,
                 const PairPacketModel& packets = {});

    [[nodiscard]] std::span<const double> scores() const noexcept { return balance_.scores(); }

    [[nodiscard]] bool service(PairResidencyIo& io, Boundary boundary, bool credit);
    // Before Engram work: join and abandon any idle transaction (including readback).
    // Prefill also joins and abandons live work; a completed slice never authorizes publication.
    void pause(PairResidencyIo& io, Pause phase);
    void check_failure() const;

    [[nodiscard]] bool active() const noexcept { return mover_.active(); }

private:
    [[nodiscard]] runtime::expert_offload::ExpertDeviceRecordCopy
    copy(const PairRecord& record, std::size_t code, PairSide destination) const;
    void commit(PairResidencyIo& io);

    PairBalance balance_;
    std::array<ops::IqPairRoundCost, kLayers> costs_{};
    std::array<std::vector<std::uint64_t>, kPairSides> spares_;
    runtime::expert_offload::ExpertDeviceMovement mover_;
    std::variant<std::monostate, PairExchange, PairMirrorRefill> plan_;
    std::array<bool, 2> search_{false, false};
    bool idle_only_ = false;
    std::exception_ptr failure_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
