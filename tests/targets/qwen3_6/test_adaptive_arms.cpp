// The Qwen3.6-family adaptive arm set, graph-topology indexing and p-less draft-temperature
// calibration; the shared arm-selection policy is tested in tests/test_adaptive_draft.cpp.

#include "targets/qwen3_6/impl/runtime/adaptive_arms.h"
#include "targets/qwen3_6/impl/runtime/p_less_draft_calibration.h"

#include "ninfer/types.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace q36 = ninfer::targets::qwen3_6;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void test_capture_set() {
    using ninfer::SpeculativeBackend;
    const auto eq = [](const std::vector<std::uint32_t>& got,
                       const std::vector<std::uint32_t>& want,
                       std::string_view msg) { expect(got == want, msg); };
    eq(q36::adaptive_draft_ks(SpeculativeBackend::Mtp, 5, false, 7), {5}, "frozen MTP {N}");
    eq(q36::adaptive_draft_ks(SpeculativeBackend::Mtp, 5, true, 7), {3, 4, 5},
       "MTP adaptive {3,4,5}");
    eq(q36::adaptive_draft_ks(SpeculativeBackend::DFlash, 5, true, 7), {3, 4, 5},
       "DFlash adaptive {3,4,5}");
    eq(q36::adaptive_draft_ks(SpeculativeBackend::DFlash, 7, true, 7), {3, 4, 5, 6, 7},
       "DFlash adaptive {3..7}");
    eq(q36::adaptive_draft_ks(SpeculativeBackend::DFlash, 15, true, 5), {3, 4, 5},
       "DFlash adaptive bounded by the target maximum");
    eq(q36::adaptive_draft_ks(SpeculativeBackend::DFlash, 4, true, 7), {4},
       "DFlash N=4 frozen {4}");
    eq(q36::adaptive_draft_ks(SpeculativeBackend::DFlash, 7, false, 7), {7}, "frozen DFlash {N}");
}

void test_seed_is_captured_min() {
    using ninfer::SpeculativeBackend;
    const auto df = q36::adaptive_draft_ks(SpeculativeBackend::DFlash, 5, true, 7);
    const auto mt = q36::adaptive_draft_ks(SpeculativeBackend::Mtp, 5, true, 7);
    expect(q36::adaptive_seed_k(df, SpeculativeBackend::DFlash) == 3,
           "seed fallback is captured.front()");
    expect(q36::adaptive_seed_k(mt, SpeculativeBackend::Mtp) == 3,
           "MTP seed is also the smallest k");
    const std::uint32_t frozen[] = {7};
    expect(q36::adaptive_seed_k(frozen, SpeculativeBackend::DFlash) == 7, "frozen |K|=1 seeds N");
}

void test_topology_class() {
    const std::uint32_t C = 4;
    expect(q36::adaptive_k_stride(C, 0) == C, "27B k_stride = C");
    expect(q36::adaptive_topology_class(0, C, 0, C, 1) == 0, "frozen topology_class B=1");
    expect(q36::adaptive_topology_class(2, C, 0, C, 1) == 2U * C, "k=third class at B=1");
}

// The p-less proposal calibration keeps the prior until warm, then picks the grid temperature with
// the greatest predicted chain length for the round's k: hop 0 alone favors 0.4, the deeper hops
// favor 0.8 enough to win a 7-draft chain. Entries past a row's extent (-1) are never read, and
// each target temperature learns separately.
void test_p_less_calibration_picks_by_block_length() {
    constexpr std::size_t grid = q36::kPLessCalibrationGrid;
    constexpr std::uint32_t k  = 7;
    static_assert(ninfer::ops::kPLessProposalCalibrationTemperatures[2] == 0.4f &&
                  ninfer::ops::kPLessProposalCalibrationTemperatures[5] == 0.8f);
    std::vector<float> alphas(grid * k, -1.0f);
    for (std::size_t j = 0; j < k; ++j) {
        for (std::size_t g = 0; g < grid; ++g) {
            float alpha = j == 0 ? 0.5f : 0.4f;
            if (g == 2) { alpha = j == 0 ? 0.80f : 0.5f; }
            if (g == 5) { alpha = j == 0 ? 0.78f : 0.9f; }
            alphas[j * grid + g] = alpha;
        }
    }
    q36::PLessDraftCalibration calibration;
    expect(q36::p_less_calibrated_draft_temperature(calibration, 1.5f, k, 0.45f) == 0.45f,
           "p-less calibration: cold start returns the prior");
    for (int round = 0; round < 12; ++round) {
        q36::p_less_calibration_observe(calibration, 1.5f, alphas, k);
    }
    // A 2-draft row leaves hops 2..6 at -1; they must not be read.
    std::vector<float> short_row(alphas.begin(), alphas.begin() + 2 * grid);
    short_row.resize(grid * k, -1.0f);
    q36::p_less_calibration_observe(calibration, 1.5f, short_row, 2);
    expect(q36::p_less_calibrated_draft_temperature(calibration, 1.5f, 1, 0.45f) == 0.4f,
           "p-less calibration: one-draft chains follow hop 0");
    expect(q36::p_less_calibrated_draft_temperature(calibration, 1.5f, k, 0.45f) == 0.8f,
           "p-less calibration: seven-draft chains follow the deep hops");
    expect(q36::p_less_calibrated_draft_temperature(calibration, 2.0f, k, 0.8f) == 0.8f &&
               q36::p_less_calibrated_draft_temperature(calibration, 2.0f, 1, 0.65f) == 0.65f,
           "p-less calibration: an unseen target temperature keeps its prior");
    bool rejected = false;
    alphas[3]     = 1.5f;
    try {
        q36::p_less_calibration_observe(calibration, 1.5f, alphas, k);
    } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "p-less calibration: an overlap above one is rejected");
    // The Program poisons the egress with NaN, so a round without the scoring kernel lands here.
    rejected  = false;
    alphas[3] = std::numeric_limits<float>::quiet_NaN();
    try {
        q36::p_less_calibration_observe(calibration, 1.5f, alphas, k);
    } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "p-less calibration: an unwritten (NaN) overlap is rejected");

    // Evidence that does not separate the grid resolves to the temperature nearest the prior
    // rather than to the first grid entry.
    q36::PLessDraftCalibration flat;
    const std::vector<float> equal(grid * k, 0.0f);
    for (int round = 0; round < 12; ++round) {
        q36::p_less_calibration_observe(flat, 2.0f, equal, k);
    }
    static_assert(ninfer::ops::kPLessProposalCalibrationTemperatures[6] == 1.0f);
    expect(q36::p_less_calibrated_draft_temperature(flat, 2.0f, k, 0.8f) == 0.8f &&
               q36::p_less_calibrated_draft_temperature(flat, 2.0f, k, 0.95f) == 1.0f,
           "p-less calibration: tied predictions stay at the prior's grid neighbour");
}

} // namespace

int main() {
    test_p_less_calibration_picks_by_block_length();
    test_capture_set();
    test_seed_is_captured_min();
    test_topology_class();
    if (failures != 0) {
        std::cerr << failures << " Qwen3.6 adaptive arm checks failed\n";
        return 1;
    }
    std::cout << "Qwen3.6 adaptive arm checks passed\n";
    return 0;
}
