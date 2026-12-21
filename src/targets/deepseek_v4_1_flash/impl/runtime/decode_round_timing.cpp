#include "targets/deepseek_v4_1_flash/impl/runtime/decode_round_timing.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/forward.h"

#include "ninfer/ops/expert_route.h"

#include "runtime/expert_offload/expert_helper.h"
#include "runtime/expert_offload/expert_helper_set.h"

#include <algorithm>
#include <bitset>
#include <charconv>
#include <cstdlib>
#include <iomanip>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace ninfer::targets::deepseek_v4_1_flash {
namespace eo = runtime::expert_offload;

namespace {
double average(double total, std::uint64_t samples) noexcept {
    return samples == 0 ? 0.0 : total / static_cast<double>(samples);
}
} // namespace

bool DecodeRoundTiming::attribution_enabled() noexcept {
    const char* value = std::getenv("NINFER_DEEPSEEK_ROUND_TIMING");
    return value != nullptr && std::string_view(value) == "attribution";
}

std::unique_ptr<DecodeRoundTiming> DecodeRoundTiming::from_environment(const DeviceContext& device,
                                                                       std::int32_t max_columns,
                                                                       std::size_t banks) {
    const char* value = std::getenv("NINFER_DEEPSEEK_ROUND_TIMING");
    if (value == nullptr) { return nullptr; }
    const std::string_view text(value);
    const bool attribution = text == "attribution";
    std::uint64_t skip     = 0;
    if (!attribution) {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), skip);
        if (error != std::errc{} || end != text.data() + text.size()) {
            throw std::invalid_argument("NINFER_DEEPSEEK_ROUND_TIMING requires a skip count or "
                                        "'attribution'");
        }
    }
    if (banks == 0 || banks > kMaxExpertHelpers) {
        throw std::invalid_argument("DeepSeek round timing: expected one or two helper banks");
    }
    return std::unique_ptr<DecodeRoundTiming>(
        new DecodeRoundTiming(device, max_columns, skip, banks, attribution));
}

DecodeRoundTiming::DecodeRoundTiming(const DeviceContext& device, std::int32_t max_columns,
                                     std::uint64_t skip, std::size_t banks, bool attribution)
    : max_columns_(max_columns), bank_count_(banks), skip_(skip), attribution_(attribution),
      timer_(device), device_stamps_(bank_count_ * sizeof(ExpertCudaRoundTimes)),
      stamps_(device_stamps().size_bytes()),
      routes_(static_cast<std::size_t>(max_columns) * kRoutes * kLayers * sizeof(std::int32_t)) {
    // The unsplit kernels only write the active layers' three stamps.
    CUDA_CHECK(cudaMemsetAsync(device_stamps_.p, 0, device_stamps().size_bytes(), device.stream));
}

bool DecodeRoundTiming::begin() {
    if (skip_ != 0) {
        --skip_;
        return false;
    }
    timer_.start();
    return true;
}

void DecodeRoundTiming::enqueue_readback(const Forward& forward, std::int32_t columns,
                                         cudaStream_t stream) {
    if (columns < 1 || columns > max_columns_) {
        throw std::logic_error("DeepSeek round timing: columns outside the readback capacity");
    }
    timer_.record_stop();
    const std::size_t row_bytes =
        static_cast<std::size_t>(columns) * kRoutes * sizeof(std::int32_t);
    CUDA_CHECK(cudaMemcpyAsync(stamps_.data(), device_stamps_.p, device_stamps().size_bytes(),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(
        cudaMemcpy2DAsync(routes_.data(), row_bytes, forward.buffers().route_ids.data,
                          static_cast<std::size_t>(forward.route_stride()) * sizeof(std::int32_t),
                          row_bytes, kLayers, cudaMemcpyDeviceToHost, stream));
}

void DecodeRoundTiming::collect_pair_latency(eo::RoundShape shape,
                                             std::span<const ExpertCudaRoundTimes, 2> stamps) {
    auto& latency = pair_latency_[shape];
    std::array<std::uint64_t, 3> ns{};
    auto last = pair_last_acquire_ns_;
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        const auto& hot      = stamps[0].cuda[0][layer];
        const auto& cold     = stamps[1].cuda[0][layer];
        const auto published = std::max(hot.publish_end, cold.publish_end);
        if (std::min(hot.publish_end, cold.publish_end) <= last || hot.acquire_start < published ||
            hot.acquire_end < hot.acquire_start || cold.acquire_start < hot.acquire_end ||
            cold.acquire_end < cold.acquire_start) {
            ++latency.invalid;
            return;
        }
        // Both banks publish before the shared and routed local experts. Only the hot acquire
        // starts immediately after that branch; cold starts after hot's wait and staging.
        ns[0] += hot.acquire_start - published;
        ns[1] += hot.acquire_end - hot.acquire_start;
        ns[2] += cold.acquire_end - cold.acquire_start;
        last = cold.acquire_end;
    }
    // These spans use one clock and need no HIP import stamps, including on split48 hot imports.
    pair_last_acquire_ns_ = last;
    ++latency.valid;
    for (std::size_t side = 0; side < ns.size(); ++side) {
        ++latency.bins[side][std::min<std::uint64_t>(ns[side] / kBinNs, kOverflowBin)];
    }
}

void DecodeRoundTiming::settle(eo::RoundShape shape, const eo::ExpertHelperSet& helpers,
                               const ExpertPlacement& experts) {
    const auto* stamps = static_cast<const ExpertCudaRoundTimes*>(stamps_.data());
    if (bank_count_ == 2) {
        collect_pair_latency(shape, std::span<const ExpertCudaRoundTimes, 2>(stamps, 2));
    }
    const float replay_ms = timer_.elapsed_ms();
    const std::size_t routes_per_layer =
        static_cast<std::size_t>(shape.rows) * shape.width * kRoutes;
    const std::span<const std::int32_t> routes(static_cast<const std::int32_t*>(routes_.data()),
                                               kLayers * routes_per_layer);
    const auto valid = [&](std::int32_t layer) {
        const auto width = experts.table(layer).records.ne[0];
        return std::ranges::all_of(
            routes.subspan(layer * routes_per_layer, routes_per_layer), [width](std::int32_t id) {
                return id == ops::kInactiveExpertRoute || (id >= 0 && id < width);
            });
    };
    const auto layers = std::views::iota(0, kLayers);
    if (!std::ranges::all_of(layers, valid)) {
        for (auto& bank : std::span(banks_).first(bank_count_)) {
            bank.ledger.add(eo::RoundSides{.shape = shape, .helper = true, .valid = false});
        }
        if (attribution_) { throw std::logic_error("invalid route ID in attributed round"); }
        // The unknown lookups make the reuse windows crossing this round incomplete.
        std::ranges::fill(last_tail_round_, 0);
        round_ = 0;
        return;
    }
    const auto* directory = experts.directory();
    eo::TailDemand tail;
    std::array<std::uint64_t, kLayers> counts{};
    std::array<std::uint64_t, kReuseWindows.size()> reused{};
    ++round_;
    last_tail_round_.resize(experts.plan().tiers.size());
    std::int32_t offset = 0;
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        const auto l = static_cast<std::size_t>(layer);
        // Count one demand lookup per distinct routed record, regardless of the number of IQ
        // jobs that read it. record_bytes below prices that logical demand, not PCIe traffic.
        std::bitset<kWideRouterStride> seen;
        for (std::size_t i = 0; i < routes_per_layer; ++i) {
            const std::int32_t id = routes[l * routes_per_layer + i];
            if (id == ops::kInactiveExpertRoute) { continue; }
            const auto expert = static_cast<std::size_t>(id);
            if (seen.test(expert)) { continue; }
            seen.set(expert);
            const std::int32_t code = offset + id;
            const bool mapped =
                directory != nullptr
                    ? directory->location(code) == eo::ExpertLocation::Ram
                    : experts.plan().tiers[static_cast<std::size_t>(code)] == ExpertTier::Host;
            if (!mapped) { continue; }
            ++counts[l];
            auto& last = last_tail_round_[static_cast<std::size_t>(code)];
            if (last != 0) {
                const std::uint64_t distance = round_ - last;
                for (std::size_t w = 0; w < kReuseWindows.size(); ++w) {
                    reused[w] += distance <= kReuseWindows[w] ? 1U : 0U;
                }
            }
            last = round_;
        }
        offset += experts.table(layer).records.ne[0];
        tail.lookups += counts[l];
        tail.record_bytes += counts[l] * static_cast<std::uint64_t>(
                                             ops::iq_expert_record_bytes(expert_codecs(layer)));
    }
    tail.misses        = tail.lookups; // No cache for mapped IQ records.
    const auto collect = [&](std::size_t bank, const eo::ExpertHelper& helper,
                             const eo::TailDemand& demand) {
        auto& timing = banks_.at(bank);
        const eo::RoundSides sides =
            helper.round_sides(shape, stamps[bank], demand, replay_ms, timing.ends);
        timing.ends = sides.ends;
        timing.ledger.add(sides);
        return sides;
    };
    const eo::RoundSides sides = collect(0, helpers.hot(), tail);
    if (bank_count_ == 2) {
        const auto cold = collect(1, helpers.helper(eo::ExpertHelperRole::Cold), {});
        if (attribution_) {
            constexpr double invalid_wait = -1.0;
            AttributedRound round{.shape      = shape,
                                  .forward_ms = replay_ms,
                                  .wait_us    = {sides.valid ? sides.cuda_wait_us : invalid_wait,
                                                 cold.valid ? cold.cuda_wait_us : invalid_wait},
                                  .tail       = tail,
                                  .layers     = {}};
            attribute(round, routes, helpers);
            attributed_.push_back(round);
        }
    }
    if (!sides.valid) { return; }
    TailStats& stats = tail_stats_[shape];
    if (tail.lookups == 0) {
        ++stats.zero_tail_rounds;
        stats.zero_tail_us += sides.replay_us;
    }
    for (std::size_t layer = 0; layer < counts.size(); ++layer) {
        auto& group = counts[layer] == 0 ? stats.resident[layer] : stats.mapped[layer];
        ++group.samples;
        group.lookups += counts[layer];
        group.local_us += sides.cuda_local[0][layer];
        group.wait_us += sides.cuda_wait[0][layer];
    }
    // Exclude left-censored samples so all four reuse windows have the same denominator.
    if (round_ > kReuseWindows.back()) {
        stats.reuse_lookups += tail.lookups;
        for (std::size_t w = 0; w < kReuseWindows.size(); ++w) { stats.reused[w] += reused[w]; }
    }
}

void DecodeRoundTiming::attribute(AttributedRound& round, std::span<const std::int32_t> routes,
                                  const eo::ExpertHelperSet& helpers) const {
    const auto per_layer = routes.size() / kLayers;
    for (std::size_t layer = 0; layer < round.layers.size(); ++layer) {
        auto& [primary, hot, cold] = round.layers[layer];
        for (const auto id : routes.subspan(layer * per_layer, per_layer)) {
            if (id < 0) { throw std::logic_error("inactive route on a helper pair"); }
            primary.set(static_cast<std::size_t>(id));
        }
        const auto read_packet = [&](const eo::ExpertHelper& helper, std::bitset<kExperts>& side) {
            for (const auto id : helper.joined_a8_packet(static_cast<std::uint32_t>(layer)).ids) {
                if (id == ops::kInactiveExpertRoute) { continue; }
                if (id < 0 || id >= kExperts || !primary.test(static_cast<std::size_t>(id))) {
                    throw std::logic_error("helper packet route absent from primary ranks");
                }
                side.set(static_cast<std::size_t>(id));
            }
        };
        // The partition assigns each record to one side for every column that uses it.
        read_packet(helpers.hot(), hot);
        read_packet(helpers.helper(eo::ExpertHelperRole::Cold), cold);
        if ((hot & cold).any()) { throw std::logic_error("route split across helper banks"); }
        primary &= ~(hot | cold);
    }
}

void DecodeRoundTiming::write_report(std::ostream& out) const {
    if (bank_count_ == 2) { out << "round-timing-bank hot\n"; }
    banks_[0].ledger.write_report(out, eo::RoundTimingLedger::Detail::ByLayer);
    if (bank_count_ == 2) {
        out << "round-timing-bank cold\n";
        banks_[1].ledger.write_report(out, eo::RoundTimingLedger::Detail::ByLayer);
    }
    std::ostringstream report;
    report << std::fixed << std::setprecision(3);
    for (const auto& [shape, timing] : pair_latency_) {
        report << "round-timing-pair rows=" << shape.rows << " width=" << shape.width
               << " valid=" << timing.valid << " invalid=" << timing.invalid;
        constexpr std::array sides{"primary-local", "hot-wait", "cold-wait"};
        for (std::size_t side = 0; timing.valid != 0 && side < sides.size(); ++side) {
            const auto& bins       = timing.bins[side];
            const auto quantile_us = [&](std::uint64_t rank) -> std::uint64_t {
                std::uint64_t count = 0;
                for (std::size_t bin = 0; bin < kOverflowBin; ++bin) {
                    count += bins[bin];
                    if (count >= rank) { return bin * kBinNs / 1'000; }
                }
                return kOverflowBin * kBinNs / 1'000;
            };
            report << ' ' << sides[side]
                   << "-p50-us=" << quantile_us(timing.valid - timing.valid / 2) << ' '
                   << sides[side] << "-p90-us=" << quantile_us(timing.valid - timing.valid / 10)
                   << ' ' << sides[side] << "-overflow=" << bins.back();
        }
        report << '\n';
    }
    for (const auto& [shape, stats] : tail_stats_) {
        report << "round-timing-tail rows=" << shape.rows << " width=" << shape.width
               << " zero-tail-rounds=" << stats.zero_tail_rounds << " zero-tail-replay-ms="
               << average(stats.zero_tail_us, stats.zero_tail_rounds) * 1e-3
               << " reuse-lookups=" << stats.reuse_lookups;
        for (std::size_t w = 0; w < kReuseWindows.size(); ++w) {
            report << " reuse-" << kReuseWindows[w] << "-pct="
                   << average(100.0 * static_cast<double>(stats.reused[w]), stats.reuse_lookups);
        }
        report << '\n';
        for (std::size_t layer = 0; layer < stats.resident.size(); ++layer) {
            const LayerGroup& resident = stats.resident[layer];
            const LayerGroup& mapped   = stats.mapped[layer];
            report << "round-timing-tail-layer rows=" << shape.rows << " width=" << shape.width
                   << " layer=" << layer << " resident-rounds=" << resident.samples
                   << " mapped-rounds=" << mapped.samples << " mapped-lookups="
                   << average(static_cast<double>(mapped.lookups), mapped.samples)
                   << " resident-local-us=" << average(resident.local_us, resident.samples)
                   << " mapped-local-us=" << average(mapped.local_us, mapped.samples)
                   << " resident-wait-us=" << average(resident.wait_us, resident.samples)
                   << " mapped-wait-us=" << average(mapped.wait_us, mapped.samples) << '\n';
        }
    }
    out << report.str();
    for (const auto& round : attributed_) {
        std::ostringstream line;
        line << "round-attribution " << round.shape.rows << ' ' << round.shape.width << ' '
             << std::setprecision(9) << round.forward_ms << ' ' << round.wait_us[0] << ' '
             << round.wait_us[1] << ' ' << round.tail.misses << ' ' << round.tail.record_bytes;
        // Least significant nibble first: the first hex digit describes packed IDs 0..3.
        for (const auto& layer : round.layers) {
            for (const auto& side : layer) {
                line << ' ';
                for (std::size_t id = 0; id < side.size(); id += 4) {
                    unsigned nibble = 0;
                    for (unsigned bit = 0; bit < 4; ++bit) {
                        if (side.test(id + bit)) { nibble |= 1U << bit; }
                    }
                    line << "0123456789abcdef"[nibble];
                }
            }
        }
        line << '\n';
        out << line.str();
    }
}

} // namespace ninfer::targets::deepseek_v4_1_flash
