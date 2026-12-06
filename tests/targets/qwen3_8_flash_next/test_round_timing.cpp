// Per-card round timing (runtime/expert_offload/round_timing.h): durations derived from synthetic
// device stamps on each card's own clock, link bytes, invalid-round accounting, per-class
// aggregation and the report line.

#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/round_timing.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next;
namespace eo = ninfer::runtime::expert_offload;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

bool near(double a, double b) { return std::abs(a - b) < 1e-9; }

// A round whose programs run in publication order with fixed per-program durations. The CUDA
// clock counts nanoseconds from 7e12 and the HIP clock 100 ticks per microsecond from 3e9, so
// any cross-card subtraction would give nonsense values. Per program on the 5090: 40 us of dense
// work, publication, 30 us of local work, then an acquire wait of `cuda_wait_ns` ns; on the
// R9700: an import wait of `hip_wait_us` (lead: 500 us for the first program), then 25 us busy.
struct Stamps {
    ExpertCudaRoundTimes cuda{};
    ExpertHipRoundTimes hip{};
};

constexpr ExpertMailboxGeometry kMoeGeometry{.layers       = 48,
                                             .routes       = 10,
                                             .scale_bytes  = 0,
                                             .result_bytes = 5120,
                                             .prefill_a8   = {2560, 4},
                                             .prefill_a16  = true};

Stamps synthetic_round(std::size_t rings, std::uint64_t cuda_wait_ns, std::uint64_t hip_wait_us,
                       std::size_t layers = kMoeOffloadLayers) {
    Stamps times;
    std::uint64_t cuda = 7'000'000'000'000ULL;
    std::uint64_t hip  = 3'000'000'000ULL;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        for (std::size_t ring = 0; ring < rings; ++ring) {
            auto& c = times.cuda.cuda[ring][layer];
            cuda += 40'000;
            c.publish_end = cuda;
            cuda += 30'000;
            c.acquire_start = cuda;
            cuda += cuda_wait_ns;
            c.acquire_end  = cuda;
            auto& h        = times.hip.hip[ring][layer];
            h.import_start = hip;
            hip += 100 * (layer == 0 && ring == 0 ? 500 : hip_wait_us);
            h.import_acquired = hip;
            hip += 100 * 25;
        }
    }
    times.hip.round_end = hip;
    return times;
}

// Every packet of `rings` rings with `columns` columns, `tokens` compact tokens and `routes`
// helper routes.
LayerPackets uniform_packets(std::size_t rings, std::uint32_t columns, std::uint32_t tokens,
                             std::uint32_t routes) {
    LayerPackets packets{};
    for (std::size_t ring = 0; ring < rings; ++ring) {
        packets[ring].fill({.columns = columns, .tokens = tokens, .routes = routes});
    }
    return packets;
}

void check_unsplit() {
    const auto times = synthetic_round(1, 12'000, 3);
    // A DMA-route packet (48 columns) moves all 48 request rows to the R9700 whatever its count.
    const auto packets = uniform_packets(1, 48, 5, 12);
    const TailDemand tail{.lookups = 64, .misses = 4, .record_bytes = 2'764'800 + 3 * 1'996'800};
    const RoundSides sides = helper_round_sides(times.cuda, times.hip, packets, tail, kMoeGeometry,
                                                {.rows = 12, .width = 4}, 0, 100.0, 15.0F, {});
    check(sides.helper && sides.valid && near(sides.replay_us, 15'000.0), "replay span");
    check(near(sides.cuda_wait_us, 48 * 12.0), "5090 acquire waits");
    check(near(sides.cuda_wait[0][17], 12.0), "5090 per-layer wait");
    // First publication to the last acquire end: 48 programs of 82 us less the first 40 us.
    check(near(sides.cuda_layer_us, 48 * 82.0 - 40.0), "5090 layer span");
    check(near(sides.hip_lead_us, 500.0) && near(sides.hip_wait_us, 47 * 3.0), "R9700 waits");
    check(near(sides.hip_busy_us, 48 * 25.0) && near(sides.hip_busy[0][47], 25.0), "R9700 busy");
    check(near(sides.hip_span_us, sides.hip_lead_us + sides.hip_wait_us + sides.hip_busy_us),
          "R9700 span decomposition");
    // 5090: 48 x 5 x (5200 + 5120) exchange bytes plus one NVFP4 and three F3 records.
    check(near(sides.link_5090_bytes, 48.0 * 5 * 10'320 + 2'764'800 + 3.0 * 1'996'800),
          "5090 link bytes");
    check(near(sides.link_r9700_bytes, 48.0 * (48 * 5200 + 5 * 5120)), "R9700 link bytes");
}

void check_split_and_ledger() {
    const RoundShape shape{.rows = 8, .width = 4, .split = true};
    const auto packets = uniform_packets(2, 16, 10, 30);
    const TailDemand tail{.lookups = 50, .misses = 2, .record_bytes = 2 * 1'996'800};
    const Stamps first     = synthetic_round(2, 0, 9);
    const RoundSides sides = helper_round_sides(first.cuda, first.hip, packets, tail, kMoeGeometry,
                                                shape, 16, 100.0, 22.0F, {});
    check(sides.ends.cuda == first.cuda.cuda[1][47].acquire_end &&
              sides.ends.hip == first.hip.round_end,
          "round ends");
    check(near(sides.cuda_wait_us, 0.0), "split 5090 waits");
    // 96 programs: one lead, 95 waits of 9 us, 96 busy intervals of 25 us.
    check(near(sides.hip_wait_us, 95 * 9.0) && near(sides.hip_wait[1][0], 9.0),
          "split R9700 waits");
    check(near(sides.hip_busy_us, 96 * 25.0) && near(sides.hip_busy[1][47], 25.0),
          "split R9700 busy, the second ring's last program ending at the round end");

    RoundTimingLedger ledger;
    ledger.add(sides);
    const Stamps second = synthetic_round(2, 2'000, 9);
    ledger.add(helper_round_sides(second.cuda, second.hip, packets, tail, kMoeGeometry, shape, 16,
                                  100.0, 24.0F, {}));
    // A round with a stamp it did not write is counted apart, without its durations.
    auto unwritten                           = synthetic_round(2, 0, 9);
    unwritten.hip.hip[1][30].import_acquired = unwritten.hip.hip[1][30].import_start - 1;
    const RoundSides invalid = helper_round_sides(unwritten.cuda, unwritten.hip, packets, tail,
                                                  kMoeGeometry, shape, 16, 100.0, 50.0F, {});
    check(!invalid.valid && near(invalid.hip_busy_us, 0.0) && near(invalid.replay_us, 50'000.0),
          "reversed stamps were accepted");
    ledger.add(invalid);
    ledger.add(primary_round_sides({.rows = 1, .width = 1},
                                   {.lookups = 10, .misses = 1, .record_bytes = 2'764'800}, 8.5F));
    const auto& classes = ledger.classes();
    check(classes.size() == 2, "shape classes");
    const auto& split = classes.at(shape);
    check(split.rounds == 2 && split.invalid_rounds == 1 && near(split.replay_us, 46'000.0) &&
              near(split.cuda_wait_us, 192.0) && near(split.routes[1][47], 60.0),
          "class sums");
    std::ostringstream report;
    ledger.write_report(report);
    check(report.str() ==
              "round-timing rows=1 width=1 split=0 helper=0 rounds=1 invalid=0 replay-ms=8.500 "
              "tail-lookups=10.0 tail-misses=1.00 5090-link-MB=2.765\n"
              "round-timing rows=8 width=4 split=1 helper=1 rounds=2 invalid=1 replay-ms=23.000 "
              "tail-lookups=50.0 tail-misses=2.00 5090-link-MB=13.901 R9700-link-MB=9.907 "
              "helper-tokens=960.0 helper-routes=2880.0 5090-wait-ms=0.096 (0.4%) "
              "5090-busy-ms=22.904 5090-layers-ms=6.776 R9700-busy-ms=2.400 R9700-wait-ms=0.855 "
              "R9700-lead-ms=0.500 R9700-span-ms=3.755\n",
          "report format:\n" + report.str());
}

// A stamp the round did not write keeps an older round's value, at or before that round's ends.
void check_rejects_stale_stamps() {
    const auto times = synthetic_round(1, 1'000, 2);
    const RoundShape shape{.rows = 2, .width = 3};
    const RoundSides fresh = helper_round_sides(times.cuda, times.hip, {}, {}, kMoeGeometry, shape,
                                                0, 100.0, 5.0F, {.cuda = 1, .hip = 1});
    check(fresh.valid, "a round after older ends was rejected");
    // The same stamps again: every one is at or before the previous round's ends.
    const RoundSides stale = helper_round_sides(times.cuda, times.hip, {}, {}, kMoeGeometry, shape,
                                                0, 100.0, 5.0F, fresh.ends);
    check(!stale.valid && stale.ends.cuda == fresh.ends.cuda, "repeated stamps were accepted");
    // One 5090 packet not rewritten in an otherwise later round.
    auto later = synthetic_round(1, 1'000, 2);
    for (auto& layer : later.cuda.cuda[0]) {
        layer.publish_end += 1'000'000'000;
        layer.acquire_start += 1'000'000'000;
        layer.acquire_end += 1'000'000'000;
    }
    for (auto& program : later.hip.hip[0]) {
        program.import_start += 1'000'000'000;
        program.import_acquired += 1'000'000'000;
    }
    later.hip.round_end += 1'000'000'000;
    check(helper_round_sides(later.cuda, later.hip, {}, {}, kMoeGeometry, shape, 0, 100.0, 5.0F,
                             fresh.ends)
              .valid,
          "a later round was rejected");
    later.cuda.cuda[0][20] = times.cuda.cuda[0][20];
    check(!helper_round_sides(later.cuda, later.hip, {}, {}, kMoeGeometry, shape, 0, 100.0, 5.0F,
                              fresh.ends)
               .valid,
          "a stale 5090 packet was accepted");
}

void check_rejects_inconsistent_split() {
    // A split shape with no first-half columns names no ring layout.
    const auto times = synthetic_round(2, 0, 1);
    check(!helper_round_sides(times.cuda, times.hip, {}, {}, kMoeGeometry,
                              {.rows = 8, .width = 4, .split = true}, 0, 100.0, 5.0F, {})
               .valid,
          "an inconsistent split was accepted");
}

void check_iq_geometry() {
    constexpr std::size_t kIqLayers = 40;
    const auto geometry             = eo::expert_mailbox_geometry(
        {.records = eo::IqExpertRecords{.layers = std::vector<ops::IqExpertCodecPair>(kIqLayers)}});
    const Stamps times = synthetic_round(1, 12'000, 3, kIqLayers);
    // Even above the DMA threshold, the Cold bank's mapped route reads only the compact rows.
    // The unused slots have packets but no stamps; their bytes must not enter the totals.
    const auto packets = uniform_packets(1, 48, 5, 12);
    const TailDemand tail{.lookups = 2, .misses = 2, .record_bytes = 17'000'000};
    const auto sides =
        helper_round_sides(times.cuda, times.hip, packets, tail, geometry, {.rows = 12, .width = 4},
                           0, 100.0, 12.0F, {}, ExpertImportRoute::Mapped);
    check(sides.valid && sides.layers == kIqLayers &&
              sides.ends.cuda == times.cuda.cuda[0][39].acquire_end &&
              near(sides.hip_busy_us, 1'000.0) && near(sides.cuda_wait_us, 480.0),
          "IQ timing must end at layer 39");
    check(near(sides.link_r9700_bytes, 40.0 * 5 * (5808 + 10240)) &&
              near(sides.link_5090_bytes, sides.link_r9700_bytes + 17'000'000),
          "IQ link payload");
    RoundTimingLedger ledger;
    ledger.add(sides);
    std::ostringstream report;
    ledger.write_report(report, RoundTimingLedger::Detail::ByLayer);
    check(report.str().ends_with(
              "round-timing-layer rows=12 width=4 split=0 layer=39 ring=0 5090-local-us=30.00 "
              "5090-wait-us=12.00 R9700-wait-us=3.00 R9700-busy-us=25.00 helper-tokens=5.00 "
              "helper-routes=12.00\n"),
          "IQ layer report must end with its last layer's means");
}
} // namespace

int main() {
    try {
        check_unsplit();
        check_split_and_ledger();
        check_rejects_stale_stamps();
        check_rejects_inconsistent_split();
        check_iq_geometry();
    } catch (const std::exception& error) {
        std::cerr << "round timing test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "round timing test passed\n";
    return 0;
}
