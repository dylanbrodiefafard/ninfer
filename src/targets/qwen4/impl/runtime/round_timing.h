#pragma once

// Per-card timing of settled decode and verification rounds (expert-helper document, "Round
// timing"). Every duration is formed within one device: the 5090's %globaltimer and the R9700's
// wall clock are not aligned, so no field compares an instant on one card with an instant on the
// other. Pure host code; the Program feeds it at settled round boundaries.

#include "targets/qwen4/impl/leaf_namespace.h"

#include "core/expert_mailbox_protocol.h"
#include "targets/qwen4/impl/runtime/expert_helper_link.h"

#include <array>
#include <cstdint>
#include <map>
#include <ostream>
#include <tuple>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {

// The shape class of a round: its rows, packed columns per row and whether its helper exchange
// was split over both rings (always false without a helper).
struct RoundShape {
    std::int32_t rows  = 0;
    std::int32_t width = 0;
    bool split         = false;

    friend bool operator<(const RoundShape& a, const RoundShape& b) noexcept {
        return std::tie(a.rows, a.width, a.split) < std::tie(b.rows, b.width, b.split);
    }
};

// Per-layer durations of a helper round, microseconds, indexed [ring][layer]; ring 1 is used
// only by split rounds.
using LayerTimes = std::array<std::array<double, kHelperGeometry.layers>, 2>;

// One helper packet, from its request header and route plane in the mailbox: its packet columns
// T, its compact tokens N (the tokens with a helper route) and its active helper routes.
struct PacketCounts {
    std::uint32_t columns = 0, tokens = 0, routes = 0;
};

using LayerPackets = std::array<std::array<PacketCounts, kHelperGeometry.layers>, 2>;

// The round's lookups and demand misses in the 5090 cache's admission domain (decode admit
// counters), per codec (ops::MoeExpertCodec order: NVFP4, F3). With a helper the domain is the F3
// records of the tail; without one every routed record. Every miss moves one whole record over
// the 5090's link, by an admitted fill or a mapped read inside the expert kernel; the counters
// are kept per round, not per layer.
struct TailDemand {
    std::array<std::uint64_t, 2> lookups{}, misses{};
};

// Logical payload bytes of one round on each card's PCIe link (headers, sequence polls, mirror
// refills and the speculative staging of the next layer's records excluded). 5090: every packet's
// request rows, N x (5120 activation + 80 route) bytes, and response rows, N x 5120, plus each
// demand miss's record (mirror refills excluded). R9700: the request rows it reads (all T rows on
// the DMA route, T >= 48, else N) and the N response rows it writes.
[[nodiscard]] double link_5090_bytes(const LayerPackets& packets, std::size_t rings,
                                     const TailDemand& tail) noexcept;
[[nodiscard]] double link_r9700_bytes(const LayerPackets& packets, std::size_t rings) noexcept;

// The final stamps of a helper round on each card's clock: its last packet's acquire end on the
// 5090 and its round-end stamp on the R9700. Every stamp a later round writes is strictly later,
// so a stamp at or before them is one the later round did not write. Zero before the first round.
struct RoundEnds {
    std::uint64_t cuda = 0, hip = 0;
};

// One settled round. Without a helper only replay_us, tail and link_5090 (records only) are set.
struct RoundSides {
    RoundShape shape;
    bool helper = false;
    // False when a helper round's stamps were not ordered as stream order guarantees for a
    // completed round or did not follow the previous round's (a stamp it did not write), or its
    // shape or request headers were inconsistent; its durations are then zero and the ledger
    // counts it apart.
    bool valid = true;
    // 5090 stream time across the round's graphs (CUDA events), host gaps between them included.
    double replay_us = 0.0;
    // 5090: the sum over layers and halves of the response acquire's wait (acquire_end -
    // acquire_start), the time the 5090 idles for an R9700 partial; and the span from the first
    // request publication to the last acquire's end.
    double cuda_wait_us  = 0.0;
    double cuda_layer_us = 0.0;
    // R9700: the span from the first import's start to the round-end stamp; the first import's
    // wait (lead_us: the 5090's work before its first publication, drafter included, and the
    // launch skew); the sum of the other imports' waits for their requests; and its busy time,
    // span - lead - wait (imports, request DMA, the expert Op and its publication).
    double hip_span_us = 0.0;
    double hip_lead_us = 0.0;
    double hip_wait_us = 0.0;
    double hip_busy_us = 0.0;
    LayerTimes cuda_wait{}, hip_wait{}, hip_busy{};
    LayerPackets packets{};
    TailDemand tail;
    double link_5090_bytes = 0.0, link_r9700_bytes = 0.0;
    // The round's final stamps, or the previous round's ends when this round is invalid.
    RoundEnds ends;
};

// Derives one helper round's RoundSides from the stamps its devices wrote and its packets.
// hip_ticks_per_us is the R9700 wall-clock rate; replay_ms the 5090 event span; previous the
// last settled round's ends. first_tokens is the primary ring's packet columns of a split round,
// 0 for an unsplit round. Programs run in publication order: per layer the primary ring's packet,
// then the split ring's. A program's R9700 busy time runs from the end of its import wait to the
// next program's import start (the round end for the last one). Inconsistent inputs give an
// invalid round.
[[nodiscard]] RoundSides helper_round_sides(const ExpertCudaRoundTimes& cuda,
                                            const ExpertHipRoundTimes& hip,
                                            const LayerPackets& packets, const TailDemand& tail,
                                            RoundShape shape, std::uint32_t first_tokens,
                                            double hip_ticks_per_us, float replay_ms,
                                            RoundEnds previous) noexcept;

// An invalid helper round: its counts and link bytes without durations, ends left at previous.
[[nodiscard]] RoundSides invalid_helper_round(RoundShape shape, const LayerPackets& packets,
                                              const TailDemand& tail, float replay_ms,
                                              RoundEnds previous) noexcept;

// A round without a helper: the 5090 stream span and its demand misses.
[[nodiscard]] RoundSides primary_round_sides(RoundShape shape, const TailDemand& tail,
                                             float replay_ms) noexcept;

// Sums of the valid RoundSides per shape class since construction, and their report. A class's
// rounds are all helper rounds or all primary rounds: the helper is fixed at startup.
class RoundTimingLedger {
public:
    struct Totals {
        std::uint64_t rounds = 0, invalid_rounds = 0;
        bool helper      = false;
        double replay_us = 0.0, cuda_wait_us = 0.0, cuda_layer_us = 0.0;
        double hip_span_us = 0.0, hip_lead_us = 0.0, hip_wait_us = 0.0, hip_busy_us = 0.0;
        LayerTimes cuda_wait{}, hip_wait{}, hip_busy{};
        // Per [ring][layer]: summed compact tokens and helper routes.
        LayerTimes tokens{}, routes{};
        double tail_lookups = 0.0, tail_misses = 0.0;
        double link_5090_bytes = 0.0, link_r9700_bytes = 0.0;
    };

    void add(const RoundSides& round);

    [[nodiscard]] const std::map<RoundShape, Totals>& classes() const noexcept { return classes_; }

    // One `round-timing` line per shape class, per-round means (milliseconds, routes, tokens,
    // MB); helper classes add the per-side fields and the 5090 wait share of the replay span.
    void write_report(std::ostream& out) const;

private:
    std::map<RoundShape, Totals> classes_;
};

} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
