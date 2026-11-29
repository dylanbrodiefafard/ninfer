#pragma once

// The startup-fixed per-class side table of mirrored routes (expert-helper document,
// "Mirrored-route side"). A decode or verification route whose record is resident on the RTX 5090
// (a mirror in a flex slot) and on helper h (its master copy) can run on either card; the table
// names one card per round shape class. It is read from a file once at startup, uploaded to the
// device before the graphs are captured and never changed while serving, so a round's outputs stay
// a pure function of its inputs, the residency snapshot at its start and this table. Pure host
// code.

#include "runtime/expert_offload/round_geometry.h"
#include "ninfer/ops/moe_helper_contract.h"
#include "runtime/expert_offload/helper_round_split.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>

namespace ninfer::runtime::expert_offload {

// Shape classes of decode and verification rounds: rows in [1, kExpertRoundMaxRows], packed columns
// per row in [1, kExpertRoundMaxWidth] and the round's split. The class of a round is the
// RoundShape the round timing ledger reports it under.
inline constexpr std::int32_t kExpertSideClasses = kExpertRoundMaxRows * kExpertRoundMaxWidth * 2;

// The table index of a round of `rows` rows of `width` columns under `split`:
// ((split * kExpertRoundMaxRows) + rows - 1) * kExpertRoundMaxWidth + width - 1, split being 0 for
// Whole and 1 for Halves. Requires rows in [1, kExpertRoundMaxRows] and width in [1,
// kExpertRoundMaxWidth]; std::invalid_argument otherwise.
[[nodiscard]] std::int32_t expert_side_class(std::int32_t rows, std::int32_t width,
                                             HelperRoundSplit split);

// One ops::MoeMirrorSide per shape class, Primary everywhere by default, so every mirrored route
// runs on the 5090. words() is the device image: I32 [kExpertSideClasses] indexed by
// expert_side_class.
class ExpertSideTable {
public:
    [[nodiscard]] ops::MoeMirrorSide side(std::int32_t rows, std::int32_t width,
                                          HelperRoundSplit split) const {
        return sides_[static_cast<std::size_t>(expert_side_class(rows, width, split))];
    }

    void set(std::int32_t rows, std::int32_t width, HelperRoundSplit split,
             ops::MoeMirrorSide side) {
        sides_[static_cast<std::size_t>(expert_side_class(rows, width, split))] = side;
    }

    [[nodiscard]] std::span<const ops::MoeMirrorSide, kExpertSideClasses> words() const noexcept {
        return sides_;
    }

    // Classes whose mirrored routes run on a helper: 0 for the default table.
    [[nodiscard]] std::int32_t helper_classes() const noexcept;

    friend bool operator==(const ExpertSideTable&, const ExpertSideTable&) = default;

private:
    std::array<ops::MoeMirrorSide, kExpertSideClasses> sides_{};
};

static_assert(sizeof(ops::MoeMirrorSide) == sizeof(std::int32_t));

/**
 * Parses a side-table file, a JSON object
 *
 *   {"format": "flash-next-expert-sides", "version": 1,
 *    "classes": [{"rows": R, "width": W, "split": S, "side": "primary" | "owner"}, ...]}
 *
 * Each entry sets the side of every class it matches; an omitted rows, width or split matches every
 * value of that field. Entries apply in file order, so a later entry overrides an earlier one
 * where they overlap, and a class no entry matches stays Primary. rows must be in [1,
 * kExpertRoundMaxRows], width in [1, kExpertRoundMaxWidth] and split a boolean; any other member,
 * value or type throws std::invalid_argument naming the entry. The table is derived offline from
 * the coefficients the round timing reports (lanes-time's timing.json); the Program never derives
 * it.
 */
[[nodiscard]] ExpertSideTable parse_expert_side_table(std::string_view json);

// Reads and parses the file at `path`; an unreadable file throws std::runtime_error, a malformed
// one std::invalid_argument, both naming the path.
[[nodiscard]] ExpertSideTable read_expert_side_table(const std::filesystem::path& path);

} // namespace ninfer::runtime::expert_offload
