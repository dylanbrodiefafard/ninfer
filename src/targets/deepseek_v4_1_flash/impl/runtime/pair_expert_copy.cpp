#include "targets/deepseek_v4_1_flash/impl/runtime/pair_expert_copy.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/flex_mirrors.h"

#include "runtime/expert_offload/expert_helper_placement.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace {
namespace eo                          = runtime::expert_offload;
constexpr auto kRecords               = static_cast<std::size_t>(kLayers) * kExperts;
constexpr auto kStampBytes            = kMaxExpertHelpers * sizeof(ExpertCudaRoundTimes);
constexpr std::uint64_t kSampleRounds = 8;
constexpr auto kCudaSliceDeadline     = std::chrono::seconds{30};

std::size_t index(PairSide side) noexcept { return static_cast<std::size_t>(side); }

eo::ExpertHelper& bank(eo::ExpertHelperSet& helpers, PairSide side) {
    return helpers.helper(static_cast<eo::ExpertHelperRole>(index(side) - 1));
}
} // namespace

PairExpertCopy::PairExpertCopy(ExpertPlacement& placement, eo::ExpertHelperSet& helpers,
                               const DeviceContext& device, std::span<const std::uint64_t> prior,
                               double half_life_lookups, std::uint64_t epoch_rounds)
    : placement_(placement), helpers_(helpers), device_(device),
      staging_(helpers.iq_readback_staging()), counts_(kRecords * sizeof(std::int64_t)),
      device_stamps_(kStampBytes), stamps_(kStampBytes),
      residency_(prior, half_life_lookups,
                 {placement.pair_spare_base(PairSide::Primary),
                  placement.pair_spare_base(PairSide::Hot),
                  placement.pair_spare_base(PairSide::Cold)},
                 placement.pair_costs()),
      epoch_rounds_(std::max(epoch_rounds, 4 * kSampleRounds)) {
    if (helpers_.size() != kMaxExpertHelpers || staging_.empty()) {
        throw std::logic_error("IQ pair movement: incomplete copy resources");
    }
    CUDA_CHECK(cudaMemsetAsync(device_stamps_.p, 0, kStampBytes, device_.stream));
}

bool PairExpertCopy::sample_round() const noexcept { return rounds_ % kSampleRounds == 0; }

std::span<ExpertCudaRoundTimes> PairExpertCopy::device_stamps() const noexcept {
    return {static_cast<ExpertCudaRoundTimes*>(device_stamps_.p), helpers_.size()};
}

void PairExpertCopy::enqueue_timing_readback() {
    CUDA_CHECK(cudaMemcpyAsync(stamps_.data(), device_stamps_.p, kStampBytes,
                               cudaMemcpyDeviceToHost, device_.stream));
}

void PairExpertCopy::note_round(eo::RoundShape shape, bool sampled) {
    ++rounds_;
    if (!sampled) { return; }
    const auto* stamps = static_cast<const ExpertCudaRoundTimes*>(stamps_.data());
    std::array<eo::RoundSides, kMaxExpertHelpers> sides;
    for (std::size_t i = 0; i < sides.size(); ++i) {
        sides[i] = helpers_.helper(static_cast<eo::ExpertHelperRole>(i))
                       .round_sides(shape, stamps[i], {}, 0, ends_[i]);
        ends_[i] = sides[i].ends;
    }
    if (!std::ranges::all_of(sides, &eo::RoundSides::valid)) { return; }
    // One fused launch publishes both banks from concurrent CTAs, so either publication can end
    // first; the later of the two is each layer's common origin. The join acquires hot, then cold.
    const auto origin = [&](std::size_t l) {
        return std::max(stamps[0].cuda[0][l].publish_end, stamps[1].cuda[0][l].publish_end);
    };
    for (std::size_t l = 0; l < kLayers; ++l) {
        const auto& hot  = stamps[0].cuda[0][l];
        const auto& cold = stamps[1].cuda[0][l];
        if (origin(l) > hot.acquire_start || hot.acquire_end > cold.acquire_start) { return; }
    }
    ++measured_;
    const bool c1 = shape.rows == 1 && shape.width == 1;
    if (c1) { ++c1_rounds_; }
    for (std::size_t l = 0; l < kLayers; ++l) {
        const auto& hot      = stamps[0].cuda[0][l];
        const auto published = origin(l);
        const auto& cost     = placement_.pair_round_cost(static_cast<std::int32_t>(l));
        // The later publication is the common P-clock origin. Ordered acquires expose a helper
        // only if they actually had to wait. Estimate hidden service from local HIP durations
        // and compact wire cost, never by subtracting clocks across devices.
        busy_[l][0] += static_cast<double>(hot.acquire_start - published);
        for (std::size_t i = 0; i < sides.size(); ++i) {
            const auto& counts = sides[i].packets[0][l];
            if (c1) {
                c1_packets_[l][i].empty += counts.tokens == 0;
                c1_packets_[l][i].single += counts.routes == 1;
            }
            if (counts.tokens == 0) { continue; }
            const auto& packet   = stamps[i].cuda[0][l];
            const auto& rate     = i == 0 ? cost.hot : cost.cold;
            const double wire_ns = static_cast<double>(counts.tokens) * rate.column_ns;
            // HIP's service already includes data movement after acquire. Wire is a floor,
            // not an additional charge for the same transfer.
            const double service_ns = std::max(1000 * sides[i].hip_busy[0][l], wire_ns);
            constexpr std::uint64_t kWaitNoiseNs = 2000;
            const double exposed_ns = packet.acquire_end - packet.acquire_start > kWaitNoiseNs
                                          ? static_cast<double>(packet.acquire_end - published)
                                          : 0;
            busy_[l][i + 1] += std::max(service_ns, exposed_ns);
            if (c1 && counts.routes == 1 && exposed_ns > 0) {
                // Calibrate from exposed singleton packets on this slot alone. Use its own
                // publication so hot is not charged for publishing cold. Hidden packets
                // cannot measure RTT and do not update the estimate.
                const auto response_ns =
                    static_cast<double>(packet.acquire_end - packet.publish_end);
                const double residual = response_ns - wire_ns - rate.record_ns;
                c1_fixed_sum_[i] +=
                    std::clamp(residual, 0.0, static_cast<double>(ops::kIqPairMaxServiceNs));
                ++c1_fixed_samples_[i];
            }
        }
    }
}

void PairExpertCopy::reset_timing() noexcept {
    busy_     = {};
    measured_ = c1_rounds_ = 0;
    c1_packets_            = {};
    c1_fixed_sum_          = {};
    c1_fixed_samples_      = {};
}

bool PairExpertCopy::service(PairResidency::Boundary boundary, const DeviceBuffer& counts,
                             bool credit) {
    const auto unobserved = rounds_ - last_counts_;
    const bool idle       = boundary == PairResidency::Boundary::Idle;
    if (unobserved >= epoch_rounds_ || (idle && unobserved >= 4 * kSampleRounds)) {
        CUDA_CHECK(cudaMemcpyAsync(counts_.data(), counts.p, counts_.size(), cudaMemcpyDeviceToHost,
                                   device_.stream));
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        const std::span snapshot(static_cast<const std::int64_t*>(counts_.data()), kRecords);
        PairPacketModel packets;
        if (c1_rounds_ != 0) {
            const auto c1_share = static_cast<double>(c1_rounds_) / static_cast<double>(measured_);
            for (std::size_t i = 0; i < kMaxExpertHelpers; ++i) {
                constexpr std::uint64_t kMinSingletonSamples = 16;
                if (c1_fixed_samples_[i] >= kMinSingletonSamples) {
                    c1_fixed_ns_[i + 1] =
                        c1_fixed_sum_[i] / static_cast<double>(c1_fixed_samples_[i]);
                }
                for (std::size_t l = 0; l < kLayers; ++l) {
                    const auto [empty, single] = c1_packets_[l][i];
                    const auto reached         = c1_rounds_ - empty;
                    packets.layers[l][i + 1]   = {
                        static_cast<double>(empty) / static_cast<double>(measured_),
                        reached == 0 ? 0
                                     : c1_share * static_cast<double>(single) /
                                           static_cast<double>(reached)};
                }
            }
        }
        packets.fixed_ns = c1_fixed_ns_;
        residency_.observe(snapshot, busy_, measured_, unobserved, packets);
        if (auto* flex = placement_.primary_mirrors()) {
            flex->observe_scores(residency_.scores());
        }
        last_counts_ = rounds_;
        reset_timing();
    }
    if (const auto* flex = placement_.primary_mirrors(); flex != nullptr && flex->refilling()) {
        return false;
    }
    return residency_.service(*this, boundary, credit);
}

void PairExpertCopy::pause(PairResidency::Pause phase) { residency_.pause(*this, phase); }

void PairExpertCopy::check_failure() const { residency_.check_failure(); }

void PairExpertCopy::read(const ExpertDeviceRecordCopy& copy, ReadFrom from, std::size_t offset,
                          std::size_t bytes) {
    if (ticket_ || offset > staging_.size() || bytes > staging_.size() - offset) {
        throw std::logic_error("IQ pair movement: invalid read slice");
    }
    const auto side    = from == ReadFrom::Source ? copy.source : copy.destination;
    const auto address = (from == ReadFrom::Source ? copy.from : copy.to) + offset;
    ticket_            = Ticket{side, std::nullopt, false, std::nullopt};
    if (side == PairSide::Primary) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr): The primary slot stores a device address.
        const auto* device_address = reinterpret_cast<const void*>(address);
        CUDA_CHECK(cudaMemcpyAsync(staging_.data() + offset, device_address, bytes,
                                   cudaMemcpyDeviceToHost, device_.copy_stream));
        CUDA_CHECK(cudaEventRecord(cuda_done_.get(), device_.copy_stream));
        ticket_->cuda_deadline = std::chrono::steady_clock::now() + kCudaSliceDeadline;
    } else {
        ticket_->bank = bank(helpers_, side)
                            .begin_bank_copy(eo::ExpertHelper::BankCopy::ToHost, address,
                                             staging_.data() + offset, bytes);
    }
    ++submitted_slices_;
}

void PairExpertCopy::write(const ExpertDeviceRecordCopy& copy, std::size_t offset,
                           std::size_t bytes) {
    if (ticket_ || offset > staging_.size() || bytes > staging_.size() - offset) {
        throw std::logic_error("IQ pair movement: invalid write slice");
    }
    ticket_ = Ticket{copy.destination, std::nullopt, true, std::nullopt};
    if (copy.destination == PairSide::Primary) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr): The primary slot stores a device address.
        auto* address = reinterpret_cast<void*>(copy.to + offset);
        CUDA_CHECK(cudaMemcpyAsync(address, staging_.data() + offset, bytes, cudaMemcpyHostToDevice,
                                   device_.copy_stream));
        CUDA_CHECK(cudaEventRecord(cuda_done_.get(), device_.copy_stream));
        ticket_->cuda_deadline = std::chrono::steady_clock::now() + kCudaSliceDeadline;
    } else {
        ticket_->bank = bank(helpers_, copy.destination)
                            .begin_bank_copy(eo::ExpertHelper::BankCopy::ToBank, copy.to + offset,
                                             staging_.data() + offset, bytes);
    }
    ++submitted_slices_;
}

bool PairExpertCopy::poll() {
    const auto& ticket = ticket_.value();
    if (ticket.side == PairSide::Primary) {
        if (!ticket.cuda_deadline) {
            throw eo::ExpertMoveError("IQ pair movement: CUDA copy has no completion fence");
        }
        const auto status = cudaEventQuery(cuda_done_.get());
        if (status == cudaErrorNotReady) {
            if (std::chrono::steady_clock::now() >= *ticket.cuda_deadline) {
                throw eo::ExpertMoveError(
                    "IQ pair movement: CUDA slice exceeded its 30 s deadline");
            }
            return false;
        }
        CUDA_CHECK(status);
    } else {
        auto& helper = bank(helpers_, ticket.side);
        if (!helper.bank_copy_done(ticket.bank.value())) { return false; }
        if (ticket.writing) { helper.retire_bank_write(ticket.bank.value()); }
    }
    ticket_.reset();
    return true;
}

void PairExpertCopy::wait() {
    // Both polls enforce the original submission deadline. HIP owns its deadline in the
    // bank ticket; cancelling must not renew it or wait indefinitely on either runtime.
    while (!poll()) { std::this_thread::sleep_for(std::chrono::microseconds{25}); }
}

void PairExpertCopy::verify(const ExpertDeviceRecordCopy& copy) {
    const auto codecs    = expert_codecs(static_cast<std::int32_t>(copy.record / kExperts));
    const auto split     = static_cast<std::size_t>(ops::iq_gate_up_plane_bytes(codecs.gate_up));
    const auto checksums = placement_.part_checksums();
    if (eo::expert_record_checksum(staging_.first(split)) != checksums[2 * copy.record] ||
        eo::expert_record_checksum(staging_.subspan(split, copy.bytes - split)) !=
            checksums[2 * copy.record + 1]) {
        throw eo::ExpertMoveError("IQ pair movement: encoded bytes mismatch at " +
                                  std::to_string(copy.record));
    }
}

std::vector<PairRecord> PairExpertCopy::snapshot() const {
    const auto pair = placement_.pair_records();
    std::vector<PairRecord> records(pair.begin(), pair.end());
    if (const auto* flex = placement_.primary_mirrors()) {
        for (std::size_t r = 0; r < records.size(); ++r) {
            records[r].flex = flex->address(r) != nullptr;
        }
    }
    return records;
}

void PairExpertCopy::publish(std::vector<PairRecord> next) {
    const auto previous = placement_.pair_records();
    for (std::size_t r = 0; r < next.size(); ++r) {
        for (std::size_t side = 0; side < kPairSides; ++side) {
            if (next[r].addresses[side] != previous[r].addresses[side]) { moved_[side].set(r); }
        }
    }
    placement_.publish_pair(std::move(next), helpers_, device_.stream);
    reset_timing();
}

void PairExpertCopy::settle_for_teardown() noexcept {
    if (!ticket_ || ticket_->side != PairSide::Primary) { return; }
    try {
        wait();
    } catch (const std::exception& error) {
        helpers_.retain_on_teardown();
        placement_.retain_primary_on_teardown();
        std::fprintf(stderr, "IQ pair movement: CUDA bulk drain failed: %s\n", error.what());
    }
}

std::int32_t PairExpertCopy::verify() {
    check_failure();
    placement_.verify_tables(device_.stream);
    if (residency_.active() || ticket_ ||
        (placement_.primary_mirrors() && placement_.primary_mirrors()->refilling())) {
        throw std::logic_error("IQ pair movement: verification needs settled staging");
    }
    const auto records = placement_.pair_records();
    for (std::size_t i = 0; i < helpers_.size(); ++i) {
        const auto actual = helpers_.helper(static_cast<eo::ExpertHelperRole>(i)).bank_table();
        if (!std::ranges::equal(
                actual, records, {}, std::identity{},
                [i](const PairRecord& record) { return record.addresses[i + 1]; })) {
            throw eo::ExpertMoveError("IQ pair movement: helper bank differs from its snapshot");
        }
    }
    // Startup already checked the original bank uploads. Read the changed fixed copies back
    // through their role's copy stream as well as checking the device-visible table entries.
    for (std::size_t side = 0; side < kPairSides; ++side) {
        for (std::size_t r = 0; r < records.size(); ++r) {
            const auto address = records[r].addresses[side];
            if (address == 0 || !moved_[side].test(r)) { continue; }
            const auto bytes = static_cast<std::size_t>(ops::iq_expert_record_bytes(
                expert_codecs(static_cast<std::int32_t>(r / kExperts))));
            ExpertDeviceRecordCopy payload{.record       = r,
                                           .record_class = {},
                                           .source       = static_cast<PairSide>(side),
                                           .destination  = PairSide::Primary,
                                           .from         = address,
                                           .to           = 0,
                                           .bytes        = bytes};
            read(payload, ReadFrom::Source, 0, bytes);
            wait();
            verify(payload);
        }
    }
    return static_cast<std::int32_t>(records.size());
}

} // namespace ninfer::targets::deepseek_v4_1_flash
