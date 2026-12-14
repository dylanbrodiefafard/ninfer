// The DSpark round width (dspark_policy.h): the round drafts the widest extent a row's own arm and
// limit allow, every row drafts that width up to its own limit, and only a row that ran its own
// arm observes the batch table.

#include "targets/deepseek_v4_1_flash/impl/runtime/dspark_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>

namespace {
namespace ds = ninfer::targets::deepseek_v4_1_flash;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void cases() {
    const auto pair = ds::dspark_batch_policy(2);
    require(pair[0].k == 5 && pair[1].k == 3 && pair[2].k == 3 && pair[3].k == 0 &&
                pair[15].k == 0 && ds::dspark_batch_policy(1)[3].k > 0,
            "the helper pair did not select its served DSpark defaults");

    // A C4 batch: a K4 row, a row whose request ceiling stepped down to K0, a K2 row, and a K4 row
    // two tokens from its output limit.
    constexpr std::array<ds::DsparkRowWidth, 4> rows{{
        {.arm = 4, .limit = 5},
        {.arm = 0, .limit = 5},
        {.arm = 2, .limit = 5},
        {.arm = 4, .limit = 1},
    }};
    const std::int32_t hops = ds::dspark_round_hops(rows);
    require(hops == 4, "the round width is not the widest arm a row's limit allows");
    constexpr std::array<std::int32_t, 4> extents{4, 4, 4, 1};
    constexpr std::array<std::int32_t, 4> observed{4, 0, 0, 0};
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const std::int32_t extent = ds::dspark_row_extent(rows[row], hops);
        require(extent == extents[row],
                "a row did not draft the round's hops its own limit allows");
        require(ds::dspark_observed_arm(rows[row], extent) == observed[row],
                "a row that did not run its own unclipped arm observed the table");
    }

    // A row whose limit equals its arm below the round's width ran its own arm.
    constexpr ds::DsparkRowWidth exact{.arm = 2, .limit = 2};
    require(ds::dspark_row_extent(exact, 4) == 2 && ds::dspark_observed_arm(exact, 2) == 2,
            "a row whose limit stops at its own arm lost its observation");

    // Limits alone never widen the round past every row's arm: a round of stepped-down rows and
    // one limited K3 row drafts the limited extent, and rows at K0 everywhere run a plain decode.
    constexpr std::array<ds::DsparkRowWidth, 3> clipped{{
        {.arm = 3, .limit = 2},
        {.arm = 0, .limit = 5},
        {.arm = 1, .limit = 0},
    }};
    require(ds::dspark_round_hops(clipped) == 2, "a clipped arm did not bound the round");
    require(ds::dspark_row_extent(clipped[1], 2) == 2 && ds::dspark_row_extent(clipped[2], 2) == 0,
            "a row drafted past its limit");
    constexpr std::array<ds::DsparkRowWidth, 2> plain{{
        {.arm = 0, .limit = 5},
        {.arm = 3, .limit = 0},
    }};
    require(ds::dspark_round_hops(plain) == 0, "a round without a drafting row drafted");
    require(ds::dspark_round_hops(std::span<const ds::DsparkRowWidth>{}) == 0,
            "an empty round drafted");
}
} // namespace

int main() {
    try {
        cases();
    } catch (const std::exception& error) {
        std::cerr << "dspark policy test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "dspark policy: round width and per-row extents passed\n";
    return 0;
}
