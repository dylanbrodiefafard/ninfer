#pragma once

// The expert bitsets of the helper split, built on the host between rounds. A layer's bitset is
// kMoeExpertMaskWords words, bit e % 32 of word e / 32 for expert e
// (ninfer/ops/moe_helper_contract.h); a table holds the trunk layers one after another.

#include "targets/mistral5/impl/runtime/expert_helper_link.h"
#include "targets/mistral5/impl/runtime/expert_placement.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS {

inline constexpr std::size_t kExpertMaskTableWords =
    std::size_t{kHelperLayers} * std::size_t{ops::kMoeExpertMaskWords};

// The trunk records at home `home`: the experts a prefill sends to that helper, and those of a
// round while no mirror is resident. The placement holds at least the trunk's records.
[[nodiscard]] inline std::vector<std::uint32_t>
home_mask(const mistral5::ExpertPlacement& placement, mistral5::ExpertHome home) {
    std::vector<std::uint32_t> words(kExpertMaskTableWords, 0);
    for (std::size_t record = 0; record < kExpertMaskTableWords * 32; ++record) {
        if (placement.home.at(record) == home) {
            words[record / 32] |= std::uint32_t{1} << (record % 32);
        }
    }
    return words;
}

/**
 * Writes the tables the split and the local partial read, for the experts each helper computes
 * (`helpers`, one table per helper, pairwise disjoint):
 *
 *   out[0]      the experts no helper computes: the local set of moe_experts_local_partial;
 *   out[1 + h]  the experts helper h does not compute: moe_expert_partition's and
 *               moe_expert_prefill_routes' local_experts for that helper.
 *
 * out holds helpers.size() + 1 tables. Throws std::invalid_argument for another size and
 * std::logic_error when two helpers would compute the same expert, which would count it twice.
 */
inline void build_split_masks(std::span<const std::span<const std::uint32_t>> helpers,
                              std::span<std::uint32_t> out) {
    if (out.size() != (helpers.size() + 1) * kExpertMaskTableWords) {
        throw std::invalid_argument("expert split masks: output size");
    }
    for (std::size_t w = 0; w < kExpertMaskTableWords; ++w) {
        std::uint32_t remote = 0;
        for (std::size_t h = 0; h < helpers.size(); ++h) {
            if (helpers[h].size() != kExpertMaskTableWords) {
                throw std::invalid_argument("expert split masks: helper table size");
            }
            const std::uint32_t computed = helpers[h][w];
            if ((remote & computed) != 0) {
                throw std::logic_error("expert split masks: an expert belongs to two helpers");
            }
            remote |= computed;
            out[(1 + h) * kExpertMaskTableWords + w] = ~computed;
        }
        out[w] = ~remote;
    }
}

} // namespace ninfer::targets::NINFER_MISTRAL5_LEAF_NS
