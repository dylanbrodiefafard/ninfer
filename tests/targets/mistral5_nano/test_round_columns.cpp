// The Mistral 5 Nano round width on the host: a round of C rows and K drafts packs C (K + 1)
// columns, at most kMaxRoundColumns, so K falls from three to two at the thirteenth row and
// to one at the seventeenth. The chain controller, given that ceiling as the Program gives it,
// neither chooses a wider count nor credits evidence to one.

#include "runtime/generation/adaptive_chain.h"
#include "targets/mistral5/impl/config.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

namespace nano = ninfer::targets::mistral5_nano;
namespace rt   = ninfer::runtime;

constexpr auto kMaxK = static_cast<std::uint32_t>(nano::kMaxDrafts);

void expect(bool condition, const char* what) {
    if (!condition) { throw std::runtime_error(what); }
}

void test_limits() {
    expect(nano::round_draft_limit(1) == 3 && nano::round_draft_limit(12) == 3,
           "up to twelve rows draft three tokens");
    expect(nano::round_draft_limit(13) == 2 && nano::round_draft_limit(16) == 2,
           "thirteen to sixteen rows draft two tokens");
    expect(nano::round_draft_limit(17) == 1 && nano::round_draft_limit(24) == 1,
           "seventeen to twenty-four rows draft one token");
    for (std::int32_t rows = 1; rows <= nano::kMaxLanes; ++rows) {
        const std::int32_t widest = rows * (nano::round_draft_limit(rows) + 1);
        expect(widest <= 48, "a round exceeds 48 packed columns");
        for (std::int32_t lanes = rows; lanes <= nano::kMaxLanes; ++lanes) {
            expect(widest <= nano::max_round_columns(lanes),
                   "the round buffers hold fewer columns than a round packs");
        }
    }
}

// Every draft is accepted, so the widest count is always the best and is what the controller
// wants; round times are flat in the count.
void test_controller(std::int32_t rows) {
    const auto limit = static_cast<std::uint32_t>(nano::round_draft_limit(rows));
    rt::ChainController<kMaxK> controller(static_cast<std::uint32_t>(nano::kMaxLanes), 4096);
    std::vector<rt::ChainEvidence<kMaxK>> evidence(static_cast<std::size_t>(rows));
    std::array<std::uint32_t, kMaxK + 1> rounds{};
    for (int round = 0; round < 400; ++round) {
        std::vector<rt::ChainRow<kMaxK>> batch;
        batch.reserve(evidence.size());
        for (const auto& row : evidence) { batch.push_back({.evidence = &row, .cap = limit}); }
        const std::uint32_t arm =
            controller.choose(batch, limit, 100, false, 1, rt::AdaptiveTimingSample::Clean).arm;
        expect(arm <= limit, "the controller chose more drafts than the round may pack");
        expect(controller.trace().arm == arm, "the trace records another count than the one used");
        ++rounds.at(arm);
        std::vector<rt::ChainOutcome<kMaxK>> outcomes;
        outcomes.reserve(evidence.size());
        for (auto& row : evidence) {
            outcomes.push_back({.evidence  = &row,
                                .extent    = std::min(arm, limit),
                                .depth     = std::min(arm, limit),
                                .committed = true,
                                .complete  = true});
        }
        controller.resolve(0.010, rt::AdaptiveTimingSample::Clean, outcomes);
    }
    expect(*std::max_element(rounds.begin(), rounds.end()) == rounds.at(limit),
           "the controller does not settle on the widest count allowed");
    for (const auto& row : evidence) {
        for (std::uint32_t hop = 0; hop < kMaxK; ++hop) {
            expect((row.common.at(hop).trials > 0.0F) == (hop < limit),
                   "evidence is credited to drafts beyond the round's count");
        }
    }
}

} // namespace

int main() {
    try {
        test_limits();
        for (const std::int32_t rows : {12, 13, 16, 17, 24}) { test_controller(rows); }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "mistral5_nano round columns passed\n";
    return EXIT_SUCCESS;
}
