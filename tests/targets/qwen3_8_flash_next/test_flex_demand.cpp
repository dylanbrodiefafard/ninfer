#include "targets/qwen3_8_flash_next/impl/runtime/flex_demand.h"
#include "targets/qwen3_8_flash_next/impl/runtime/flex_value.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

namespace {
namespace fn = ninfer::targets::qwen3_8_flash_next;

int failures = 0;

void expect(bool value, const char* message) {
    if (!value) {
        std::cerr << message << '\n';
        ++failures;
    }
}

void test_warm_flex() {
    constexpr std::array<std::uint32_t, 1> kTail{0b111};
    constexpr std::array<std::uint32_t, 1> kMirrors{0b1111000};
    std::array<std::uint64_t, 32> counts{2, 0, 0, 20, 3, 0, 3};
    expect(fn::flex_tail_weight(1) == 10 && fn::flex_tail_weight(4) == 6 &&
               fn::flex_tail_weight(8) == 1 && fn::flex_tail_weight(12) == 1,
           "tail weights at C1, C4, C8 and above the measured range");
    const auto check = [&](std::int32_t rows, std::size_t slots, auto codes) {
        const auto warm = fn::plan_warm_flex(kTail, kMirrors, counts, slots, rows);
        bool exact      = warm.size() == codes.size();
        for (std::size_t rank = 0; exact && rank < codes.size(); ++rank) {
            exact = warm[rank].code == codes[rank] && warm[rank].flex_slot == slots - 1 - rank &&
                    warm[rank].mirror == (codes[rank] >= 3);
        }
        expect(exact, "warm records, classes and slots in weighted order");
    };
    check(1, 3, std::array{0, 3, 4});          // tail wins the cross-class tie
    check(8, 3, std::array{3, 4, 6});          // at C8 the whole tail can lose
    check(8, 9, std::array{3, 4, 6, 0, 1, 2}); // fallback tail, no zero-count mirror
    counts[0] = std::numeric_limits<std::uint64_t>::max() / 10 + 1;
    counts[3] = std::numeric_limits<std::uint64_t>::max();
    check(1, 1, std::array{0}); // weighted tail value exceeds U64 without wrapping
}

} // namespace

int main() {
    test_warm_flex();
    // NVFP4 geometry: 244 pages = 15,616 tokens and 84 F3 slots per extent, 12 extents.
    constexpr std::int64_t kTokens = 244 * 64;
    expect(kTokens == 15616, "NVFP4 extent is 15,616 tokens");
    const auto base = fn::plan_flex_demand(10000, 8915, 84, 12, kTokens);
    expect(base.slots == 1085 && base.extents == 13 - 1 && base.tokens == 12 * kTokens,
           "ceil(1085 / 84) = 13 extents is bounded by the 12-extent region");
    const auto exact = fn::plan_flex_demand(8915 + 168, 8915, 84, 12, kTokens);
    expect(exact.slots == 168 && exact.extents == 2 && exact.tokens == 2 * kTokens,
           "a demand of whole extents needs no rounding");
    const auto round_up = fn::plan_flex_demand(8915 + 169, 8915, 84, 12, kTokens);
    expect(round_up.extents == 3 && round_up.tokens == 3 * kTokens,
           "one slot beyond an extent needs the next whole extent");
    const auto covered = fn::plan_flex_demand(8915, 8915, 84, 12, kTokens);
    expect(covered.slots == 0 && covered.extents == 0 && covered.tokens == 0,
           "records that fit the fixed slots have no flex demand");
    const auto surplus = fn::plan_flex_demand(100, 8915, 84, 12, kTokens);
    expect(surplus.slots == 0 && surplus.tokens == 0, "surplus fixed slots never go negative");
    // A helper placement narrows the admission domain: fewer admittable records, same fixed slots.
    const auto helper = fn::plan_flex_demand(8915 + 84, 8915, 84, 12, kTokens);
    expect(helper.extents == 1 && helper.tokens == kTokens, "a narrower domain shrinks demand");
    // BF16 geometry: 122 pages = 7,808 tokens and 108 slots per extent.
    const auto bf16 = fn::plan_flex_demand(1000 + 109, 1000, 108, 5, 122 * 64);
    expect(bf16.slots == 109 && bf16.extents == 2 && bf16.tokens == 2 * 7808,
           "BF16 geometry rounds to its own extent size");
    const auto none = fn::plan_flex_demand(5000, 1000, 0, 0, kTokens);
    expect(none.extents == 0 && none.tokens == 0, "a pool without a flex region has no demand");
    return failures == 0 ? 0 : 1;
}
