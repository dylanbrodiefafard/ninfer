#include "runtime/expert_offload/round_timing.h"

#include <cstdio>
#include <stdexcept>

namespace ninfer::runtime::expert_offload {
namespace {
// Logical PCIe payload: no headers, sequence polls, mirror fills or lookahead staging. The
// 5090 publishes N compact rows, the R9700 imports N (all T on the DMA route), and both move N
// result rows. The 5090 also fetches any demand records absent from VRAM.
void set_link_bytes(RoundSides& sides, ExpertMailboxGeometry geometry,
                    ExpertImportRoute route) noexcept {
    sides.link_5090_bytes      = static_cast<double>(sides.tail.record_bytes);
    const double request_bytes = static_cast<double>(kExpertActivationBytes + geometry.scale_bytes +
                                                     2 * expert_route_plane_bytes(geometry));
    const double response_bytes = geometry.result_bytes;
    const std::size_t rings     = sides.shape.split ? 2 : 1;
    for (std::size_t ring = 0; ring < rings; ++ring) {
        for (std::size_t layer = 0; layer < sides.layers; ++layer) {
            const PacketCounts& packet = sides.packets[ring][layer];
            const auto read =
                expert_request_dma(route, packet.columns) ? packet.columns : packet.tokens;
            sides.link_5090_bytes += packet.tokens * (request_bytes + response_bytes);
            sides.link_r9700_bytes += read * request_bytes + packet.tokens * response_bytes;
        }
    }
}

// The time from `start` to `end` of one device clock, in microseconds; a reversed pair (a stamp
// the round did not write) clears `ordered` and gives 0.
double elapsed_us(std::uint64_t start, std::uint64_t end, double ticks_per_us, bool& ordered) {
    if (end < start) {
        ordered = false;
        return 0.0;
    }
    return static_cast<double>(end - start) / ticks_per_us;
}
} // namespace

RoundSides helper_round_sides(const ExpertCudaRoundTimes& cuda, const ExpertHipRoundTimes& hip,
                              const LayerPackets& packets, const TailDemand& tail,
                              ExpertMailboxGeometry geometry, RoundShape shape,
                              std::uint32_t first_tokens, double hip_ticks_per_us, float replay_ms,
                              RoundEnds previous, ExpertImportRoute route) noexcept {
    RoundSides sides =
        invalid_helper_round(shape, packets, tail, geometry, replay_ms, previous, route);
    if (sides.layers == 0 || !(hip_ticks_per_us > 0.0) || shape.split != (first_tokens != 0)) {
        return sides;
    }
    const std::size_t rings     = shape.split ? 2 : 1;
    constexpr double kCudaPerUs = 1e3; // %globaltimer counts nanoseconds.
    // Every packet's 5090 stamps follow the previous round's; the R9700 chain below links every
    // program, so its first import following the previous round end covers all of them.
    bool ordered = hip.hip[0][0].import_start > previous.hip;
    for (std::size_t layer = 0; layer < sides.layers; ++layer) {
        for (std::size_t ring = 0; ring < rings; ++ring) {
            const auto& stamps = cuda.cuda[ring][layer];
            ordered &= stamps.publish_end > previous.cuda;
            sides.cuda_local[ring][layer] =
                elapsed_us(stamps.publish_end, stamps.acquire_start, kCudaPerUs, ordered);
            const double wait =
                elapsed_us(stamps.acquire_start, stamps.acquire_end, kCudaPerUs, ordered);
            sides.cuda_wait[ring][layer] = wait;
            sides.cuda_wait_us += wait;
            const auto& program = hip.hip[ring][layer];
            // The next program in publication order: the other ring's packet of this layer, or
            // the first packet of the next layer; the round-end stamp follows the last.
            const bool last_ring     = ring + 1 == rings;
            const bool last_layer    = layer + 1 == sides.layers;
            const std::uint64_t next = !last_ring    ? hip.hip[ring + 1][layer].import_start
                                       : !last_layer ? hip.hip[0][layer + 1].import_start
                                                     : hip.round_end;
            const double import_wait = elapsed_us(program.import_start, program.import_acquired,
                                                  hip_ticks_per_us, ordered);
            const double busy =
                elapsed_us(program.import_acquired, next, hip_ticks_per_us, ordered);
            sides.hip_wait[ring][layer] = import_wait;
            sides.hip_busy[ring][layer] = busy;
            if (layer == 0 && ring == 0) {
                sides.hip_lead_us = import_wait;
            } else {
                sides.hip_wait_us += import_wait;
            }
            sides.hip_busy_us += busy;
        }
    }
    const auto& last = cuda.cuda[rings - 1][sides.layers - 1];
    sides.cuda_layer_us =
        elapsed_us(cuda.cuda[0][0].publish_end, last.acquire_end, kCudaPerUs, ordered);
    sides.hip_span_us =
        elapsed_us(hip.hip[0][0].import_start, hip.round_end, hip_ticks_per_us, ordered);
    if (!ordered) {
        return invalid_helper_round(shape, packets, tail, geometry, replay_ms, previous, route);
    }
    sides.valid = true;
    sides.ends  = {.cuda = last.acquire_end, .hip = hip.round_end};
    return sides;
}

RoundSides invalid_helper_round(RoundShape shape, const LayerPackets& packets,
                                const TailDemand& tail, ExpertMailboxGeometry geometry,
                                float replay_ms, RoundEnds previous,
                                ExpertImportRoute route) noexcept {
    const std::uint32_t layers = expert_mailbox_geometry_valid(geometry) ? geometry.layers : 0;
    RoundSides sides{.shape     = shape,
                     .layers    = layers,
                     .helper    = true,
                     .valid     = false,
                     .replay_us = static_cast<double>(replay_ms) * 1e3,
                     .packets   = packets,
                     .tail      = tail,
                     .ends      = previous};
    set_link_bytes(sides, geometry, route);
    return sides;
}

RoundSides primary_round_sides(RoundShape shape, const TailDemand& tail, float replay_ms) noexcept {
    return {.shape           = shape,
            .replay_us       = static_cast<double>(replay_ms) * 1e3,
            .tail            = tail,
            .link_5090_bytes = static_cast<double>(tail.record_bytes)};
}

void RoundTimingLedger::add(const RoundSides& round) {
    Totals& totals = classes_[round.shape];
    totals.helper  = round.helper;
    if (!round.valid) {
        ++totals.invalid_rounds;
        return;
    }
    totals.layers = round.layers;
    ++totals.rounds;
    totals.replay_us += round.replay_us;
    totals.cuda_wait_us += round.cuda_wait_us;
    totals.cuda_layer_us += round.cuda_layer_us;
    totals.hip_span_us += round.hip_span_us;
    totals.hip_lead_us += round.hip_lead_us;
    totals.hip_wait_us += round.hip_wait_us;
    totals.hip_busy_us += round.hip_busy_us;
    const std::size_t rings = round.shape.split ? 2 : 1;
    for (std::size_t ring = 0; ring < rings; ++ring) {
        for (std::size_t layer = 0; layer < round.layers; ++layer) {
            totals.cuda_local[ring][layer] += round.cuda_local[ring][layer];
            totals.cuda_wait[ring][layer] += round.cuda_wait[ring][layer];
            totals.hip_wait[ring][layer] += round.hip_wait[ring][layer];
            totals.hip_busy[ring][layer] += round.hip_busy[ring][layer];
            totals.tokens[ring][layer] += round.packets[ring][layer].tokens;
            totals.routes[ring][layer] += round.packets[ring][layer].routes;
        }
    }
    totals.tail_lookups += static_cast<double>(round.tail.lookups);
    totals.tail_misses += static_cast<double>(round.tail.misses);
    totals.link_5090_bytes += round.link_5090_bytes;
    totals.link_r9700_bytes += round.link_r9700_bytes;
}

void RoundTimingLedger::write_report(std::ostream& out, Detail detail) const {
    for (const auto& [shape, totals] : classes_) {
        // A class of invalid rounds alone reports its count with zero means.
        const double n = totals.rounds == 0 ? 1.0 : static_cast<double>(totals.rounds);
        const auto ms  = [n](double sum_us) { return sum_us / n * 1e-3; };
        const auto sum = [](const LayerTimes& layers) {
            double total = 0.0;
            for (const auto& ring : layers) {
                for (const double value : ring) { total += value; }
            }
            return total;
        };
        char line[768];
        const auto write_line = [&](int length) {
            if (length < 0 || static_cast<std::size_t>(length) >= sizeof(line)) {
                throw std::logic_error("round timing: report line overflow");
            }
            out << line << '\n';
        };
        int length = std::snprintf(
            line, sizeof(line),
            "round-timing rows=%d width=%d split=%d helper=%d rounds=%llu invalid=%llu "
            "replay-ms=%.3f tail-lookups=%.1f tail-misses=%.2f 5090-link-MB=%.3f",
            shape.rows, shape.width, shape.split ? 1 : 0, totals.helper ? 1 : 0,
            static_cast<unsigned long long>(totals.rounds),
            static_cast<unsigned long long>(totals.invalid_rounds), ms(totals.replay_us),
            totals.tail_lookups / n, totals.tail_misses / n, totals.link_5090_bytes / n * 1e-6);
        if (totals.helper && length > 0 && static_cast<std::size_t>(length) < sizeof(line)) {
            const double share =
                totals.replay_us > 0.0 ? 100.0 * totals.cuda_wait_us / totals.replay_us : 0.0;
            length += std::snprintf(
                line + length, sizeof(line) - static_cast<std::size_t>(length),
                " R9700-link-MB=%.3f helper-tokens=%.1f helper-routes=%.1f 5090-wait-ms=%.3f "
                "(%.1f%%) 5090-busy-ms=%.3f 5090-layers-ms=%.3f R9700-busy-ms=%.3f "
                "R9700-wait-ms=%.3f R9700-lead-ms=%.3f R9700-span-ms=%.3f",
                totals.link_r9700_bytes / n * 1e-6, sum(totals.tokens) / n, sum(totals.routes) / n,
                ms(totals.cuda_wait_us), share, ms(totals.replay_us - totals.cuda_wait_us),
                ms(totals.cuda_layer_us), ms(totals.hip_busy_us), ms(totals.hip_wait_us),
                ms(totals.hip_lead_us), ms(totals.hip_span_us));
        }
        write_line(length);
        if (detail != Detail::ByLayer || totals.rounds == 0) { continue; }
        const std::size_t rings = shape.split ? 2 : 1;
        for (std::size_t layer = 0; layer < totals.layers; ++layer) {
            for (std::size_t ring = 0; ring < rings; ++ring) {
                write_line(std::snprintf(
                    line, sizeof(line),
                    "round-timing-layer rows=%d width=%d split=%d layer=%zu ring=%zu "
                    "5090-local-us=%.2f 5090-wait-us=%.2f R9700-wait-us=%.2f R9700-busy-us=%.2f "
                    "helper-tokens=%.2f helper-routes=%.2f",
                    shape.rows, shape.width, shape.split ? 1 : 0, layer, ring,
                    totals.cuda_local[ring][layer] / n, totals.cuda_wait[ring][layer] / n,
                    totals.hip_wait[ring][layer] / n, totals.hip_busy[ring][layer] / n,
                    totals.tokens[ring][layer] / n, totals.routes[ring][layer] / n));
            }
        }
    }
}

} // namespace ninfer::runtime::expert_offload
