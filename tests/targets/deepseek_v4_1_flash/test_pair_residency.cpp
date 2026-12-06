#include "targets/deepseek_v4_1_flash/impl/runtime/pair_residency.h"

#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ds  = ninfer::targets::deepseek_v4_1_flash;
namespace eo  = ninfer::runtime::expert_offload;
namespace ops = ninfer::ops;

namespace {

constexpr auto kRecords         = static_cast<std::size_t>(ds::kLayers) * ds::kExperts;
constexpr std::uint64_t kRounds = 64;
constexpr std::array<std::uint64_t, 3> kSpares{1ULL << 36, 2ULL << 36, 3ULL << 36};
constexpr ops::IqPairRoundCost kCost{
    .primary = {10000, 300, 0}, .hot = {10000, 300, 0}, .cold = {10000, 1000, 0}};

std::size_t at(ds::PairSide side) { return static_cast<std::size_t>(side); }

void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

std::vector<ds::PairRecord> inventory() {
    std::vector<ds::PairRecord> records(kRecords);
    for (std::size_t r = 0; r < kRecords; ++r) {
        const auto side            = r % 3;
        records[r].owner           = static_cast<ds::PairSide>(side);
        records[r].addresses[side] = (r + 1) * 256;
    }
    return records;
}

std::array<ops::IqPairRoundCost, ds::kLayers> costs() {
    std::array<ops::IqPairRoundCost, ds::kLayers> out{};
    out.fill(kCost);
    return out;
}

void policy() {
    const std::vector<std::uint64_t> prior(kRecords);
    const auto layer_costs = costs();
    auto records           = inventory();
    for (std::size_t source = 0; source < 3; ++source) {
        for (std::size_t dest = 0; dest < 3; ++dest) {
            if (source == dest) { continue; }
            // On this fixture rates are equal and only one record contributes a hit. Set one
            // unique receiver with 15 us slack; the other has only 5 us. The exact peak
            // falls by 5 us only for the selected exchange, so ties take the first record.
            ds::PairBalance balance(prior, 64);
            std::vector<std::int64_t> counts(kRecords);
            counts[source] = kRounds;
            ds::PairLayerBusyNs busy{};
            busy[0].fill(15000 * kRounds);
            busy[0][source] = 20000 * kRounds;
            busy[0][dest]   = 5000 * kRounds;
            balance.observe(counts, busy, kRounds, kRounds);
            const ds::PairExchange expected{std::min(source, dest), std::max(source, dest)};
            require(balance.exchange(records, layer_costs, true) == expected,
                    "the peak-minimizing exchange or record-order tie-break was not exact");
            if (source == 2 || dest == 2) {
                require(!balance.exchange(records, layer_costs, false),
                        "live selection used the cold link");
            }
            records[source].flex = true;
            require(!balance.exchange(records, layer_costs, true),
                    "candidate already serves from flex");
            records[source].flex = false;
            balance.published(expected);
            require(!balance.exchange(records, layer_costs, true),
                    "cooldown allowed immediate churn");
        }
    }
    ds::PairBalance balance(prior, 64);
    std::vector<std::int64_t> counts(kRecords);
    counts[0] = kRounds;
    ds::PairLayerBusyNs busy{};
    busy[0] = {20000 * kRounds, 10000 * kRounds, 10000 * kRounds};
    balance.observe(counts, busy, 0, kRounds);
    require(!balance.exchange(records, layer_costs, true),
            "an unmeasured branch authorized an exchange");
    counts[0] += kRounds;
    busy[0] = {20000 * kRounds, 19750 * kRounds, 19900 * kRounds};
    balance.observe(counts, busy, kRounds, kRounds);
    require(!balance.exchange(records, layer_costs, true), "settled balance crossed the deadband");
}

void sorted_search() {
    const std::vector<std::uint64_t> prior(kRecords);
    ds::PairBalance balance(prior, 32768);
    auto layer_costs             = costs();
    layer_costs[0].hot.fixed_ns  = 16000;
    layer_costs[0].cold.fixed_ns = 2000;
    auto records                 = inventory();
    std::vector<std::int64_t> counts(kRecords);
    counts[0] = kRounds;
    ds::PairLayerBusyNs busy{};
    busy[0] = {30000 * kRounds, 5000 * kRounds, 5000 * kRounds};
    ds::PairPacketModel packets;
    packets.layers[0][1].create_fraction = packets.layers[0][2].create_fraction = 1;
    balance.observe(counts, busy, kRounds, kRounds, packets);
    require(balance.exchange(records, layer_costs, true) == ds::PairExchange{0, 2},
            "the startup first-packet costs did not distinguish the two helper slots");
    packets.fixed_ns[1] = 2000;
    packets.fixed_ns[2] = 16000;
    counts[0] += kRounds;
    balance.observe(counts, busy, kRounds, kRounds, packets);
    require(balance.exchange(records, layer_costs, true) == ds::PairExchange{0, 1},
            "the measured first-packet costs did not override the startup slot costs");

    ds::PairBalance singleton(prior, 32768);
    std::vector<std::int64_t> singleton_counts(kRecords);
    singleton_counts[2] = kRounds;
    ds::PairPacketModel singleton_packets;
    singleton_packets.fixed_ns[2]                  = 16000;
    singleton_packets.layers[0][2].remove_fraction = 1;
    busy[0] = {12000 * kRounds, 18000 * kRounds, 33000 * kRounds};
    singleton.observe(singleton_counts, busy, kRounds, kRounds, singleton_packets);
    require(singleton.exchange_gain({0, 2}, records, layer_costs) == 8500,
            "removing the cold singleton did not credit its first-packet cost");

    std::mt19937 random(127);
    bool payback_changed_selection = false;
    const auto eligible            = [&records](std::size_t r) {
        return !records[r].flex && std::ranges::count(records[r].addresses, 0) == 2;
    };
    for (std::size_t epoch = 0; epoch < 6; ++epoch) {
        std::array<double, ds::kLayers> hits{};
        for (std::size_t r = 0; r < counts.size(); ++r) {
            const auto hits_now = random() % (kRounds + 1);
            counts[r] += static_cast<std::int64_t>(hits_now);
            hits[r / ds::kExperts] += static_cast<double>(hits_now);
            records[r].flex  = random() % 8 == 0;
            const auto owner = at(records[r].owner);
            if (owner != 0) {
                records[r].addresses[3 - owner] = r % 7 == 0 ? (1ULL << 32) + 256 * r : 0;
            }
        }
        for (std::size_t l = 0; l < ds::kLayers; ++l) {
            // Stress the payback cutoff on some edges without increasing the time of a
            // marginal record read. The resulting margin can outweigh a better layer peak.
            layer_costs[l].primary.column_ns = (l + epoch) % 4 < 2 ? ops::kIqPairMaxColumnNs : 300;
            layer_costs[l].hot.column_ns     = (l + epoch) % 3 == 0 ? ops::kIqPairMaxColumnNs : 300;
            layer_costs[l].cold.column_ns = (l + epoch) % 2 == 0 ? ops::kIqPairMaxColumnNs : 1000;
            for (std::size_t side = 0; side < 3; ++side) {
                busy[l][side] = static_cast<double>((10 + random() % 70) * 1000 * kRounds);
                packets.layers[l][side] = {static_cast<double>(random() % 5) / 4,
                                           static_cast<double>(random() % 5) / 4};
            }
        }
        balance.observe(counts, busy, kRounds, kRounds, packets);
        for (const bool allow_cold : {false, true}) {
            std::optional<ds::PairExchange> best, best_without_payback;
            double best_gain = 0, best_without_payback_gain = 0;
            for (std::size_t l = 0; l < ds::kLayers; ++l) {
                const auto start = l * ds::kExperts;
                const auto stop  = start + ds::kExperts;
                double weight    = 0;
                for (std::size_t r = start; r < stop; ++r) { weight += balance.scores()[r]; }
                const auto factor = hits[l] / (weight * kRounds);
                const auto before = std::ranges::max(busy[l]) / kRounds;
                const auto& cost  = layer_costs[l];
                const std::array rates{cost.primary, cost.hot, cost.cold};
                const auto bytes = static_cast<double>(
                    ops::iq_expert_record_bytes(ds::expert_codecs(static_cast<std::int32_t>(l))));
                for (std::size_t a = start; a < stop; ++a) {
                    const auto i = at(records[a].owner);
                    if (!eligible(a) || (!allow_cold && i == 2)) { continue; }
                    for (std::size_t b = a + 1; b < stop; ++b) {
                        const auto j = at(records[b].owner);
                        if (!eligible(b) || i == j || (!allow_cold && j == 2)) { continue; }
                        const auto delta = (balance.scores()[a] - balance.scores()[b]) * factor;
                        const std::array moved{-delta, delta};
                        const std::array sides{i, j};
                        auto peak = busy[l][3 - i - j] / kRounds;
                        for (std::size_t k = 0; k < 2; ++k) {
                            const auto s     = sides[k];
                            const auto n     = moved[k];
                            const auto reach = packets.layers[l][s];
                            const double fixed =
                                s == 0 ? 0 : packets.fixed_ns[s].value_or(rates[s].fixed_ns);
                            const double marginal =
                                fixed * (n < 0 ? reach.remove_fraction : reach.create_fraction);
                            const auto after = busy[l][s] / kRounds + n * rates[s].record_ns +
                                               std::clamp(n, -1.0, 1.0) * marginal;
                            peak             = std::max(peak, after);
                        }
                        const double copy_ns  = 2 * bytes *
                                                (rates[i].column_ns + rates[j].column_ns) /
                                                (ds::kIqHelperColumnWireBytes * 2048.0);
                        const double deadband = std::max(2500.0, before * 0.05);
                        const double gain     = before - peak - std::max(deadband, copy_ns);
                        if (gain > best_gain) {
                            best      = ds::PairExchange{a, b};
                            best_gain = gain;
                        }
                        const double without_payback = before - peak - deadband;
                        if (without_payback > best_without_payback_gain) {
                            best_without_payback      = ds::PairExchange{a, b};
                            best_without_payback_gain = without_payback;
                        }
                    }
                }
            }
            require(balance.exchange(records, layer_costs, allow_cold) == best,
                    "ranked selection disagreed with the exhaustive fixed-packet oracle");
            payback_changed_selection |=
                best && best_without_payback && best != best_without_payback;
        }
    }
    require(payback_changed_selection, "the search fixtures did not exercise copy payback");
}

class Banks final : public ds::PairResidencyIo {
public:
    Banks() : records(inventory()) {}

    std::vector<ds::PairRecord> snapshot() const override { return records; }

    void read(const eo::ExpertDeviceRecordCopy& copy, ReadFrom from, std::size_t offset,
              std::size_t bytes) override {
        const bool from_owner = from == ReadFrom::Source;
        const auto& record    = records[copy.record];
        require(!pending && (from_owner ? record.owner == copy.source &&
                                              record.addresses[at(copy.source)] == copy.from
                                        : complete.at({copy.destination, copy.to}) == copy.record),
                "read did not match the durable record or its complete unpublished destination");
        if (offset == 0) {
            staged       = copy.record;
            reading_back = !from_owner;
            read_bytes = written = 0;
            verified             = false;
        }
        require(staged == copy.record && offset == read_bytes && bytes != 0 &&
                    bytes <= eo::ExpertDeviceMovement::kSliceBytes &&
                    read_bytes + bytes <= copy.bytes,
                "read skipped an encoded slice");
        read_bytes += bytes;
        pending = true;
        ++submissions;
    }

    void write(const eo::ExpertDeviceRecordCopy& copy, std::size_t offset,
               std::size_t bytes) override {
        require(!pending && verified && staged == copy.record && offset == written &&
                    bytes <= eo::ExpertDeviceMovement::kSliceBytes && written + bytes <= copy.bytes,
                "write preceded validation or skipped a slice");
        for (const auto& record : records) {
            require(record.addresses[at(copy.destination)] != copy.to,
                    "copy overwrote a published slot");
        }
        written += bytes;
        if (written == copy.bytes) { complete[{copy.destination, copy.to}] = copy.record; }
        pending = true;
        ++submissions;
    }

    bool poll() override {
        require(pending, "poll lacked the bank's ticket");
        if (!ready) { return false; }
        pending = false;
        return true;
    }

    void wait() override {
        require(pending, "drain lacked the bank's ticket");
        ++waits;
        if (timed_out) { throw std::runtime_error("injected slice deadline"); }
        pending = false;
    }

    void verify(const eo::ExpertDeviceRecordCopy& copy) override {
        require(!pending && read_bytes == copy.bytes && staged == copy.record,
                "checksum ran early");
        if (bad_checksum || (reading_back && corrupt_destination)) {
            throw std::runtime_error("injected checksum failure");
        }
        readbacks += reading_back;
        verified = true;
    }

    void publish(std::vector<ds::PairRecord> next) override {
        require(!pending, "publication raced with a bank write");
        for (std::size_t r = 0; r < next.size(); ++r) {
            require(next[r].addresses[at(next[r].owner)] != 0 && next[r].flex == records[r].flex,
                    "publication changed KV ownership or lost the durable copy");
            for (std::size_t side = 0; side < 3; ++side) {
                const auto address = next[r].addresses[side];
                if (address != 0 && address != records[r].addresses[side]) {
                    require(complete.at({static_cast<ds::PairSide>(side), address}) == r,
                            "publication exposed incomplete or wrong bytes");
                }
            }
        }
        if (bad_publish) { throw std::runtime_error("injected bank publication failure"); }
        records = std::move(next);
        ++publications;
    }

    std::vector<ds::PairRecord> records;
    std::map<std::pair<ds::PairSide, std::uint64_t>, std::size_t> complete;
    std::size_t staged = 0, read_bytes = 0, written = 0, submissions = 0, publications = 0,
                waits = 0, readbacks = 0;
    bool pending = false, ready = true, verified = false, bad_checksum = false, bad_publish = false;
    bool reading_back = false, corrupt_destination = false, timed_out = false;
};

void drain(ds::PairResidency& pair, Banks& banks, ds::PairResidency::Boundary boundary) {
    for (int i = 0; i < 128; ++i) {
        const auto issued = banks.submissions;
        if (!pair.service(banks, boundary, true)) { return; }
        require(banks.submissions <= issued + 1, "more than one transfer submitted per boundary");
    }
    throw std::runtime_error("pair residency did not reach a settled boundary");
}

void transactions() {
    using Boundary = ds::PairResidency::Boundary;
    using Pause    = ds::PairResidency::Pause;
    using Side     = ds::PairSide;
    const std::vector<std::uint64_t> prior(kRecords);
    std::vector<std::int64_t> counts(kRecords);
    const auto layer_costs = costs();
    ds::PairLayerBusyNs busy{};
    for (std::size_t source = 0; source < 3; ++source) {
        const std::size_t dest  = (source + 1) % 3;
        const std::size_t other = (source + 2) % 3;
        ds::PairResidency pair(prior, 64, kSpares, layer_costs);
        Banks banks;
        counts.assign(kRecords, 0);
        counts[source]  = kRounds;
        busy[0][source] = 20000 * kRounds;
        busy[0][dest]   = 5000 * kRounds;
        busy[0][other]  = 10000 * kRounds;
        pair.observe(counts, busy, kRounds, kRounds);
        banks.records[source].flex = true;
        require(!pair.service(banks, Boundary::Idle, true), "flex-held durable record was moved");
        banks.records[source].flex = false; // A KV reservation retired this copy.
        counts[source] += kRounds;
        pair.observe(counts, busy, kRounds, kRounds);
        require(pair.service(banks, Boundary::Idle, true), "swap did not issue its first read");
        banks.ready = false;
        require(pair.service(banks, Boundary::Idle, true) && banks.submissions == 1 &&
                    banks.publications == 0,
                "outstanding read did not hold the transaction");
        const bool cold = source == 2 || dest == 2;
        pair.pause(banks, cold ? Pause::Decode : Pause::Prefill);
        require(banks.waits == 1 && banks.publications == 0 && !pair.active(),
                "a prefill or an interrupted cold transfer published an unpublished record");
        banks.ready = true;
        drain(pair, banks, cold ? Boundary::Idle : Boundary::Decode);
        require(banks.publications == 1 && banks.records[source].owner == static_cast<Side>(dest) &&
                    banks.records[dest].owner == static_cast<Side>(source),
                "swap published the wrong owners");
        require(banks.readbacks == (cold ? 2U : 0U), "wrong idle/live readback policy");
        if (!cold) {
            // A later epoch exposes H1 instead of P. The exact reverse uses the retired
            // source slots as its destinations, after the cooldown's lookup volume passes.
            counts[source] += kRounds;
            std::swap(busy[0][source], busy[0][dest]);
            pair.observe(counts, busy, kRounds, kRounds);
            drain(pair, banks, Boundary::Decode);
            require(banks.publications == 2 && banks.records[source].owner == Side::Primary &&
                        banks.records[source].addresses[0] == 256 &&
                        banks.records[dest].addresses[1] == 512,
                    "opposite imbalance did not rotate the retired slots back into service");
        }
    }

    ds::PairResidency stale(prior, 64, kSpares, layer_costs);
    Banks stale_banks;
    counts.assign(kRecords, 0);
    counts[0] = kRounds;
    busy[0]   = {20000 * kRounds, 5000 * kRounds, 10000 * kRounds};
    stale.observe(counts, busy, kRounds, kRounds);
    require(stale.service(stale_banks, Boundary::Decode, true), "no staged exchange to recheck");
    counts[0] += kRounds;
    busy[0].fill(20000 * kRounds);
    stale.observe(counts, busy, kRounds, kRounds);
    drain(stale, stale_banks, Boundary::Decode);
    require(stale_banks.publications == 0,
            "an obsolete candidate was published after balance recovered");

    ds::PairResidency mirror(prior, 64, kSpares, layer_costs);
    Banks banks;
    banks.records[2].addresses[1] = 1ULL << 32;
    counts.assign(kRecords, 0);
    counts[5] = kRounds;
    mirror.observe(counts, {}, 0, kRounds);
    drain(mirror, banks, Boundary::Decode);
    require(banks.submissions == 0, "peer refill submitted during decode");
    drain(mirror, banks, Boundary::Idle);
    require(banks.records[2].addresses[1] == 0 && banks.records[5].addresses[1] != 0 &&
                banks.records[5].owner == Side::Cold && banks.publications == 1 &&
                banks.readbacks == 1,
            "peer mirror replacement changed durable ownership or picked the wrong victim");

    enum class Fault { Publication, Source, Destination, Deadline };
    for (const auto fault :
         {Fault::Publication, Fault::Source, Fault::Destination, Fault::Deadline}) {
        ds::PairResidency broken(prior, 64, kSpares, layer_costs);
        Banks failure;
        failure.bad_checksum        = fault == Fault::Source;
        failure.bad_publish         = fault == Fault::Publication;
        failure.corrupt_destination = fault == Fault::Destination;
        failure.timed_out           = fault == Fault::Deadline;
        counts.assign(kRecords, 0);
        counts[0] = kRounds;
        busy[0]   = {20000 * kRounds, 5000 * kRounds, 10000 * kRounds};
        broken.observe(counts, busy, kRounds, kRounds);
        bool threw = false;
        try {
            if (fault == Fault::Deadline) {
                require(broken.service(failure, Boundary::Idle, true), "missing issued slice");
                broken.pause(failure, Pause::Decode);
            } else {
                drain(broken, failure, Boundary::Idle);
            }
        } catch (const std::runtime_error&) { threw = true; }
        require(threw && failure.publications == 0 && failure.records[0].owner == Side::Primary,
                "failure published a new host snapshot");
        threw = false;
        try {
            broken.check_failure();
        } catch (const std::runtime_error&) { threw = true; }
        require(threw, "failure did not poison the next forward");
    }
}

} // namespace

int main() {
    try {
        policy();
        sorted_search();
        transactions();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "IQ pair residency: %s\n", error.what());
        return 1;
    }
    return 0;
}
