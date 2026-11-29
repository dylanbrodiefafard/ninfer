// The startup side table of mirrored routes (runtime/expert_offload/expert_side_table.h): the class
// index is a bijection onto the device image the Forward indexes, every class decision a table
// makes (the default, the gate's split table and file-order overrides) is the expected side in both
// the accessor and the device word, and the file grammar rejects malformed input. The partition's
// use of the word is checked against its oracle on the GPU
// (tests/ops/test_moe_expert_partition.cpp).

#include "runtime/expert_offload_names.h"
#include "runtime/expert_offload/expert_side_table.h"

#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::targets::qwen3_8_flash_next;

void check(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

constexpr HelperRoundSplit kSplits[] = {HelperRoundSplit::Whole, HelperRoundSplit::Halves};

std::string shape_name(std::int32_t rows, std::int32_t width, HelperRoundSplit split) {
    return "rows " + std::to_string(rows) + " width " + std::to_string(width) +
           (split == HelperRoundSplit::Halves ? " halves" : " whole");
}

void check_class_bijection() {
    std::vector<int> hits(kExpertSideClasses, 0);
    for (const HelperRoundSplit split : kSplits) {
        for (std::int32_t rows = 1; rows <= kMaxLanes; ++rows) {
            for (std::int32_t width = 1; width <= kDflashWidth; ++width) {
                const std::int32_t index = expert_side_class(rows, width, split);
                check(index >= 0 && index < kExpertSideClasses,
                      "class index out of range for " + shape_name(rows, width, split));
                ++hits[static_cast<std::size_t>(index)];
            }
        }
    }
    for (const int hit : hits) { check(hit == 1, "the class index is not a bijection"); }
    for (const auto& [rows, width] : {std::pair{0, 1}, std::pair{kMaxLanes + 1, 1}, std::pair{1, 0},
                                      std::pair{1, kDflashWidth + 1}}) {
        bool threw = false;
        try {
            static_cast<void>(expert_side_class(rows, width, HelperRoundSplit::Whole));
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "an out-of-range shape got a class: " +
                         shape_name(rows, width, HelperRoundSplit::Whole));
    }
}

// Every class decision of `table` against `want(rows, width, split)`, through the accessor and
// through the device image the Forward indexes.
template <class Want>
void check_decisions(const ExpertSideTable& table, const std::string& label, Want want) {
    for (const HelperRoundSplit split : kSplits) {
        for (std::int32_t rows = 1; rows <= kMaxLanes; ++rows) {
            for (std::int32_t width = 1; width <= kDflashWidth; ++width) {
                const ops::MoeMirrorSide expected = want(rows, width, split);
                const std::string at              = label + ", " + shape_name(rows, width, split);
                check(table.side(rows, width, split) == expected, at + ": wrong side");
                check(table.words()[static_cast<std::size_t>(
                          expert_side_class(rows, width, split))] == expected,
                      at + ": wrong device word");
            }
        }
    }
}

ExpertSideTable parsed(std::string_view classes) {
    return parse_expert_side_table(
        R"({"format": "flash-next-expert-sides", "version": 1, "classes": )" +
        std::string(classes) + "}");
}

void check_default_and_files() {
    const ExpertSideTable fallback;
    check(fallback.helper_classes() == 0, "the default table has helper classes");
    check_decisions(fallback, "default", [](std::int32_t, std::int32_t, HelperRoundSplit) {
        return ops::MoeMirrorSide::Primary;
    });
    check(parsed("[]") == fallback, "an empty class list is not the default table");

    // The gate's file table: every pipelined class on the helper.
    const ExpertSideTable split_helper = parsed(R"([{"split": true, "side": "owner"}])");
    check(split_helper.helper_classes() == kMaxLanes * kDflashWidth,
          "the split table names the wrong number of helper classes");
    check_decisions(split_helper, "split on helper",
                    [](std::int32_t, std::int32_t, HelperRoundSplit split) {
                        return split == HelperRoundSplit::Halves ? ops::MoeMirrorSide::Owner
                                                                 : ops::MoeMirrorSide::Primary;
                    });

    // File order: the later entry overrides one class of the earlier one; omitted fields match all.
    const ExpertSideTable ordered = parsed(R"([
        {"side": "owner"},
        {"rows": 8, "width": 4, "split": true, "side": "primary"},
        {"rows": 1, "side": "primary"}])");
    check_decisions(
        ordered, "ordered", [](std::int32_t rows, std::int32_t width, HelperRoundSplit split) {
            const bool primary =
                rows == 1 || (rows == 8 && width == 4 && split == HelperRoundSplit::Halves);
            return primary ? ops::MoeMirrorSide::Primary : ops::MoeMirrorSide::Owner;
        });
}

void check_rejects(std::string_view json, const std::string& what) {
    bool threw = false;
    try {
        static_cast<void>(parse_expert_side_table(json));
    } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "accepted " + what);
}

void check_errors() {
    const std::string head = R"({"format": "flash-next-expert-sides", "version": 1, "classes": )";
    check_rejects("not json", "invalid JSON");
    check_rejects(R"({"format": "flash-next-expert-sides", "version": 2, "classes": []})",
                  "another version");
    check_rejects(R"({"format": "other", "version": 1, "classes": []})", "another format");
    check_rejects(R"({"format": "flash-next-expert-sides", "version": 1})", "missing classes");
    check_rejects(R"({"format": "flash-next-expert-sides", "version": 1, "classes": [],
                      "extra": 0})",
                  "an unknown top-level member");
    check_rejects(head + R"({}})", "classes that are not an array");
    check_rejects(head + R"([{"split": true}]})", "an entry without a side");
    check_rejects(head + R"([{"side": "helper1"}]})", "a second helper");
    check_rejects(head + R"([{"rows": 0, "side": "primary"}]})", "rows 0");
    check_rejects(head + R"([{"rows": 13, "side": "primary"}]})", "rows 13");
    check_rejects(head + R"([{"width": 9, "side": "primary"}]})", "width 9");
    check_rejects(head + R"([{"width": 2.5, "side": "primary"}]})", "a fractional width");
    check_rejects(head + R"([{"split": 1, "side": "primary"}]})", "a numeric split");
    check_rejects(head + R"([{"lanes": 4, "side": "primary"}]})", "an unknown entry member");
}
} // namespace

int main() {
    try {
        check_class_bijection();
        check_default_and_files();
        check_errors();
    } catch (const std::exception& error) {
        std::cerr << "expert side table test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "expert side table test passed\n";
    return 0;
}
