#include "runtime/speculation/p_less_calibration.h"

#include "ninfer/ops/speculative_round.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace speculation = ninfer::runtime::speculation;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

// The p-less proposal calibration keeps the prior until warm, then picks the grid temperature with
// the greatest predicted chain length for the round's k: hop 0 alone favors 0.4, the deeper hops
// favor 0.8 enough to win a 7-draft chain. Entries past a row's extent (-1) are never read, and
// each target temperature learns separately.
void test_p_less_calibration_picks_by_block_length() {
    constexpr std::size_t grid = speculation::kPLessCalibrationGrid;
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
    speculation::PLessDraftCalibration<7> calibration;
    expect(speculation::p_less_calibrated_draft_temperature(calibration, 1.5f, k, 0.45f) == 0.45f,
           "p-less calibration: cold start returns the prior");
    for (int round = 0; round < 12; ++round) {
        speculation::p_less_calibration_observe(calibration, 1.5f, alphas, k);
    }
    // A 2-draft row leaves hops 2..6 at -1; they must not be read.
    std::vector<float> short_row(alphas.begin(), alphas.begin() + 2 * grid);
    short_row.resize(grid * k, -1.0f);
    speculation::p_less_calibration_observe(calibration, 1.5f, short_row, 2);
    expect(speculation::p_less_calibrated_draft_temperature(calibration, 1.5f, 1, 0.45f) == 0.4f,
           "p-less calibration: one-draft chains follow hop 0");
    expect(speculation::p_less_calibrated_draft_temperature(calibration, 1.5f, k, 0.45f) == 0.8f,
           "p-less calibration: seven-draft chains follow the deep hops");
    expect(speculation::p_less_calibrated_draft_temperature(calibration, 2.0f, k, 0.8f) == 0.8f &&
               speculation::p_less_calibrated_draft_temperature(calibration, 2.0f, 1, 0.65f) ==
                   0.65f,
           "p-less calibration: an unseen target temperature keeps its prior");
    bool rejected = false;
    alphas[3]     = 1.5f;
    try {
        speculation::p_less_calibration_observe(calibration, 1.5f, alphas, k);
    } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "p-less calibration: an overlap above one is rejected");
    // The Program poisons the egress with NaN, so a round without the scoring kernel lands here.
    rejected  = false;
    alphas[3] = std::numeric_limits<float>::quiet_NaN();
    try {
        speculation::p_less_calibration_observe(calibration, 1.5f, alphas, k);
    } catch (const std::runtime_error&) { rejected = true; }
    expect(rejected, "p-less calibration: an unwritten (NaN) overlap is rejected");

    // Evidence that does not separate the grid resolves to the temperature nearest the prior
    // rather than to the first grid entry.
    speculation::PLessDraftCalibration<7> flat;
    const std::vector<float> equal(grid * k, 0.0f);
    for (int round = 0; round < 12; ++round) {
        speculation::p_less_calibration_observe(flat, 2.0f, equal, k);
    }
    static_assert(ninfer::ops::kPLessProposalCalibrationTemperatures[6] == 1.0f);
    expect(speculation::p_less_calibrated_draft_temperature(flat, 2.0f, k, 0.8f) == 0.8f &&
               speculation::p_less_calibrated_draft_temperature(flat, 2.0f, k, 0.95f) == 1.0f,
           "p-less calibration: tied predictions stay at the prior's grid neighbour");
}

// The request-local calibration keeps the 0.4 prior until a grid temperature's shrunk mean
// overlap beats it, skips withheld (negative) entries, rejects an overlap above one, and halves a
// grid entry's evidence once it holds 256 observations.
void test_request_calibration() {
    constexpr std::size_t grid = speculation::kPLessCalibrationGrid;
    static_assert(ninfer::ops::kPLessProposalCalibrationTemperatures[5] == 0.8f);
    speculation::PLessRequestCalibration calibration;
    expect(calibration.draft_temperature == 0.4f, "request calibration: the prior is 0.4");
    std::vector<float> row(2 * grid, 0.6f);
    row[5]        = 0.9f;
    row[grid + 5] = -1.0f;
    calibration.observe(row, 2);
    expect(calibration.draft_temperature == 0.8f && calibration.counts[5] == 1 &&
               calibration.counts[0] == 2,
           "request calibration: a better overlap wins and a withheld entry is skipped");
    for (int round = 0; round < 200; ++round) { calibration.observe(row, 2); }
    expect(calibration.counts[0] == 146 && calibration.counts[5] == 201,
           "request calibration: evidence halves at 256 observations");
    bool rejected = false;
    row[0]        = 1.5f;
    try {
        calibration.observe(row, 1);
    } catch (const std::logic_error&) { rejected = true; }
    expect(rejected, "request calibration: an overlap above one is rejected");
}

} // namespace

int main() {
    test_p_less_calibration_picks_by_block_length();
    test_request_calibration();
    if (failures != 0) {
        std::cerr << failures << " p-less calibration check(s) failed\n";
        return 1;
    }
    std::cout << "p-less calibration tests passed\n";
    return 0;
}
