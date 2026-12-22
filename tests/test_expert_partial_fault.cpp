// CPU checks of the partial-fault decision logic: which card and layer a round's findings are
// attributed to, and the line that reports them.
#include "runtime/expert_offload/partial_fault.h"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace eo = ninfer::runtime::expert_offload;
using ninfer::ops::PartialFaultCounts;

constexpr std::size_t kLayers = 40;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct Finding {
    std::size_t helper, layer;
    PartialFaultCounts counts;
};

std::vector<PartialFaultCounts> table(std::size_t helpers, std::initializer_list<Finding> found) {
    std::vector<PartialFaultCounts> counts(helpers * kLayers);
    for (const Finding& f : found) { counts.at(f.helper * kLayers + f.layer) = f.counts; }
    return counts;
}

bool contains(std::string_view text, std::string_view part) {
    return text.find(part) != std::string_view::npos;
}

void clean_round() {
    require(!eo::attribute_partial_faults(table(2, {}), 2), "a clean round reported a fault");
    require(!eo::attribute_partial_faults({}, 1), "an empty table reported a fault");
}

// The cold card damages layer 9; later findings on either card are consequences.
void one_origin() {
    const auto found = eo::attribute_partial_faults(
        table(2, {{1, 9, {5120, 0}}, {0, 10, {7, 1}}, {1, 39, {0, 3}}}), 2);
    require(found.has_value(), "no fault was attributed");
    const auto& report = found.value();
    require(report.first_layer == 9, "wrong first damaged layer");
    const auto& [hot, cold] = report.cards;
    require(!hot.origin && hot.first_layer == 10U && hot.nonfinite == 7 && hot.out_of_range == 1 &&
                hot.at_origin.nonfinite == 0,
            "a later finding was attributed to the hot card");
    require(cold.origin && cold.first_layer == 9U && cold.nonfinite == 5120 &&
                cold.out_of_range == 3 && cold.at_origin.nonfinite == 5120 &&
                cold.at_origin.out_of_range == 0,
            "the cold card's findings were not attributed to it");
    const std::string line = eo::partial_fault_message(
        report,
        {.phase = "decode", .pcis = {"0000:03:00.0", "0000:16:00.0"}, .sequences = {71, 72}});
    require(contains(line, "decode round, first at layer 9") &&
                contains(line, "card 0000:16:00.0 (cold) round=72 layer=9 nonfinite=5120 "
                               "out_of_range=0 (whole round: nonfinite=5120 out_of_range=3)") &&
                contains(line, "card 0000:03:00.0 (hot) round=71 only later, from layer 10 "
                               "(whole round: nonfinite=7 out_of_range=1)"),
            "the log line lost the card, layer, round or counts");
    require(!contains(line, "both cards"), "one origin was reported as a common cause");
}

// Both cards in the first layer: neither can be cleared (their common input may be damaged).
void shared_origin() {
    const auto found = eo::attribute_partial_faults(table(2, {{0, 0, {0, 2}}, {1, 0, {1, 0}}}), 2);
    require(found.has_value(), "no fault was attributed");
    const auto& report = found.value();
    require(report.first_layer == 0 && report.cards[0].origin && report.cards[1].origin,
            "two cards damaged in one layer must both be named");
    const std::string line = eo::partial_fault_message(
        report, {.phase = "decode", .pcis = {"0000:03:00.0", "0000:16:00.0"}, .sequences = {1, 1}});
    require(contains(line, "both cards at once"), "a possible common cause was not reported");
}

void single_helper() {
    const auto found = eo::attribute_partial_faults(table(1, {{0, 39, {0, 1}}}), 1);
    require(found.has_value(), "no fault was attributed");
    const auto& report = found.value();
    require(report.first_layer == 39 && report.cards[0].origin && !report.cards[1].first_layer,
            "a single helper's finding was lost");
    const std::string line = eo::partial_fault_message(
        report, {.phase = "prefill", .pcis = {"0000:03:00.0", ""}, .sequences = {5, 0}});
    require(contains(line, "prefill round, first at layer 39") && !contains(line, "(cold)"),
            "an absent helper was reported");
}

// One card may read wrongly twice; its third wrong read, or stored damage, stops the server.
void recheck_verdicts() {
    using eo::RecheckVerdict;
    require(eo::recheck_verdict(true, 0) == RecheckVerdict::Continue &&
                eo::recheck_verdict(true, 1) == RecheckVerdict::Continue,
            "a tolerated transient read stopped the server");
    require(eo::recheck_verdict(true, 2) == RecheckVerdict::Unreliable,
            "a third transient read was tolerated");
    require(eo::recheck_verdict(false, 0) == RecheckVerdict::Damaged &&
                eo::recheck_verdict(false, 2) == RecheckVerdict::Damaged,
            "stored damage was tolerated");
}

void invalid_table() {
    const std::vector<PartialFaultCounts> counts(3);
    for (const std::size_t helpers : {0U, 2U, 3U}) {
        try {
            static_cast<void>(eo::attribute_partial_faults(counts, helpers));
        } catch (const std::invalid_argument&) { continue; }
        throw std::runtime_error("an inconsistent table was accepted");
    }
}
} // namespace

int main() {
    try {
        clean_round();
        one_origin();
        shared_origin();
        single_helper();
        invalid_table();
        recheck_verdicts();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_partial_fault: %s\n", error.what());
        return 1;
    }
    std::puts("OK expert_partial_fault");
    return 0;
}
