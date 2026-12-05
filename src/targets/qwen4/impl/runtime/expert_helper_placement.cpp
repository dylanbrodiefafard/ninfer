#include "targets/qwen4/impl/runtime/expert_helper_placement.h"

#include <algorithm>
#include <string>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ninfer::targets::NINFER_QWEN4_LEAF_NS {
namespace {
constexpr std::size_t kEntries = 48 * 512;

std::size_t record_bytes(ops::MoeExpertCodec codec) {
    return static_cast<std::size_t>(ops::moe_expert_record_bytes(codec));
}
} // namespace

ExpertPlacementTier ExpertHelperPlacement::tier(std::size_t index) const {
    if (index >= kEntries || local_eligibility.size() != kEntries / 32 ||
        primary_mask.size() != kEntries / 32) {
        throw std::out_of_range("helper ownership index");
    }
    const auto bit = std::uint32_t{1} << (index % 32);
    if ((primary_mask[index / 32] & bit) != 0) { return ExpertPlacementTier::Primary; }
    return (local_eligibility[index / 32] & bit) == 0 ? ExpertPlacementTier::Helper
                                                      : ExpertPlacementTier::Tail;
}

bool ExpertHelperPlacement::helper_owns(std::size_t index) const {
    return tier(index) == ExpertPlacementTier::Helper;
}

void ExpertHelperPlacement::validate(std::span<const ops::MoeExpertCodec> codecs) const {
    const auto fail = [](const std::string& what) {
        throw std::logic_error("expert placement: " + what);
    };
    if (codecs.size() != kEntries || primary_mask.size() != kEntries / 32 ||
        local_eligibility.size() != kEntries / 32 || admission_mask.size() != kEntries / 32 ||
        primary_slot.size() != kEntries) {
        fail("shapes are not [48,512]");
    }
    const auto bit = [](const std::vector<std::uint32_t>& mask, std::size_t index) {
        return (mask[index / 32] >> (index % 32) & 1U) != 0;
    };
    std::array<std::vector<bool>, 2> slot_taken;
    for (std::size_t tag = 0; tag < 2; ++tag) {
        slot_taken[tag].assign(static_cast<std::size_t>(primary_counts[tag]), false);
    }
    std::array<std::int32_t, 3> tiers{}; // P, H, T
    std::int32_t admitted = 0;
    for (std::size_t i = 0; i < kEntries; ++i) {
        const auto tag     = static_cast<std::size_t>(codecs[i]);
        const bool primary = bit(primary_mask, i);
        const bool local   = bit(local_eligibility, i);
        if (tag >= 2) { fail("unsupported codec at record " + std::to_string(i)); }
        if (primary && !local) { fail("pinned record " + std::to_string(i) + " is not local"); }
        const bool tail = local && !primary;
        ++tiers[primary ? 0 : (tail ? 2 : 1)];
        if ((primary_slot[i] >= 0) != primary) {
            fail("record " + std::to_string(i) + " has a fixed slot exactly when it is not pinned");
        }
        if (primary) {
            const auto slot = static_cast<std::size_t>(primary_slot[i]);
            if (slot >= slot_taken[tag].size() || slot_taken[tag][slot]) {
                fail("pinned record " + std::to_string(i) + " has a repeated or out-of-range slot");
            }
            slot_taken[tag][slot] = true;
        }
        const bool admit = bit(admission_mask, i);
        if (admit != (tail && codecs[i] == ops::MoeExpertCodec::F3G32)) {
            fail("admission is not exactly the F3 records of the tail at record " +
                 std::to_string(i));
        }
        admitted += admit ? 1 : 0;
    }
    const auto sum = [](const std::array<std::int32_t, 2>& counts) {
        return counts[0] + counts[1];
    };
    if (tiers[0] != sum(primary_counts) || tiers[1] != sum(helper_counts) ||
        tiers[2] != sum(tail_counts) || admitted != admission_count) {
        fail("tier counts do not match the masks");
    }
}

ExpertHelperPlacement plan_expert_helper(std::span<const ops::MoeExpertCodec> codecs,
                                         std::span<const std::uint64_t> counts,
                                         std::array<std::int32_t, 2> fixed, std::size_t free_bytes,
                                         std::size_t reserve_bytes, std::size_t flex_f3_slots) {
    if (codecs.size() != kEntries || counts.size() != kEntries || fixed[0] < 0 || fixed[1] < 0) {
        throw std::invalid_argument("expert helper placement requires [48,512] and nonnegative "
                                    "fixed capacity");
    }
    if (free_bytes < reserve_bytes) {
        throw std::invalid_argument(
            "expert helper free VRAM is smaller than its non-record reserve");
    }
    ExpertHelperPlacement result;
    result.budget_bytes = (free_bytes - reserve_bytes) / 256 * 256;
    result.local_eligibility.assign(kEntries / 32, ~std::uint32_t{0});
    result.primary_mask.assign(kEntries / 32, 0);
    result.admission_mask.assign(kEntries / 32, 0);
    result.mirror_mask.assign(kEntries / 32, 0);
    result.primary_slot.assign(kEntries, -1);
    std::array<std::vector<std::size_t>, 2> by_codec;
    for (std::size_t i = 0; i < kEntries; ++i) {
        const auto tag = static_cast<std::size_t>(codecs[i]);
        if (tag >= 2) { throw std::invalid_argument("expert helper placement: unsupported codec"); }
        by_codec[tag].push_back(i);
        if (counts[i] > std::numeric_limits<std::uint64_t>::max() - result.total_routes) {
            throw std::overflow_error("expert helper CALIB sum overflow");
        }
        result.total_routes += counts[i];
    }
    std::vector<std::size_t> complement;
    for (std::size_t tag = 0; tag < 2; ++tag) {
        auto& order = by_codec[tag];
        if (static_cast<std::size_t>(fixed[tag]) > order.size()) {
            throw std::invalid_argument("expert helper fixed capacity exceeds codec count");
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
        });
        for (std::int32_t slot = 0; slot < fixed[tag]; ++slot) {
            const auto i = order[static_cast<std::size_t>(slot)];
            result.primary_mask[i / 32] |= std::uint32_t{1} << (i % 32);
            ++result.primary_counts[tag];
            result.primary_bytes[tag] += record_bytes(codecs[i]);
            result.primary_routes += counts[i];
        }
        complement.insert(complement.end(), order.begin() + fixed[tag], order.end());
        result.remaining_counts[tag] = static_cast<std::int32_t>(order.size());
    }
    std::array<std::int32_t, 2> next_slot{};
    for (std::size_t i = 0; i < kEntries; ++i) {
        if ((result.primary_mask[i / 32] >> (i % 32) & 1U) != 0) {
            result.primary_slot[i] = next_slot[static_cast<std::size_t>(codecs[i])]++;
        }
    }
    // The bank's admission order over the complement: count / record_bytes descending, ties to the
    // lower index, and with Nvfp4First every NVFP4 record ahead of every F3 record.
    const auto ordered = [&](ExpertBankOrder order) {
        std::vector<std::size_t> sorted = complement;
        std::sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
            if (order == ExpertBankOrder::Nvfp4First && codecs[a] != codecs[b]) {
                return codecs[a] == ops::MoeExpertCodec::Nvfp4G16;
            }
            const auto lhs = static_cast<unsigned __int128>(counts[a]) * record_bytes(codecs[b]);
            const auto rhs = static_cast<unsigned __int128>(counts[b]) * record_bytes(codecs[a]);
            return lhs != rhs ? lhs > rhs : a < b;
        });
        return sorted;
    };
    // The records the bank admits in `sorted` order: each whole record that still fits, continuing
    // past one that does not.
    const auto admitted = [&](const std::vector<std::size_t>& sorted) {
        std::vector<bool> bank(kEntries, false);
        std::size_t left = result.budget_bytes;
        for (const auto i : sorted) {
            const auto bytes = record_bytes(codecs[i]);
            if (bytes <= left) {
                left -= bytes;
                bank[i] = true;
            }
        }
        return bank;
    };
    // An NVFP4 record of T is read from mapped host memory on every lookup (flex slots are
    // F3-only), while an F3 record of T is served from a flex slot once admitted. Nvfp4First trades
    // the bank's coldest F3 records for the NVFP4 records the ratio order leaves in T, which pays
    // only while the F3 tail it leaves fits the flex slots; otherwise the ratio order stands. When
    // the ratio order leaves no NVFP4 record in T, both orders admit the same set.
    std::vector<std::size_t> sorted = ordered(ExpertBankOrder::Nvfp4First);
    std::vector<bool> bank          = admitted(sorted);
    const auto f3_tail              = std::ranges::count_if(complement, [&](std::size_t i) {
        return codecs[i] == ops::MoeExpertCodec::F3G32 && !bank[i];
    });
    result.bank_order               = ExpertBankOrder::Nvfp4First;
    if (static_cast<std::size_t>(f3_tail) > flex_f3_slots) {
        result.bank_order = ExpertBankOrder::Ratio;
        sorted            = ordered(ExpertBankOrder::Ratio);
        bank              = admitted(sorted);
    }
    for (const auto i : sorted) {
        const auto bytes = record_bytes(codecs[i]);
        const auto tag   = static_cast<std::size_t>(codecs[i]);
        if (!bank[i]) {
            ++result.tail_counts[tag];
            result.tail_bytes[tag] += bytes;
            result.tail_routes += counts[i];
            if (codecs[i] == ops::MoeExpertCodec::F3G32) {
                result.admission_mask[i / 32] |= std::uint32_t{1} << (i % 32);
                ++result.admission_count;
            }
            continue;
        }
        result.local_eligibility[i / 32] &= ~(std::uint32_t{1} << (i % 32));
        if (codecs[i] == ops::MoeExpertCodec::F3G32) {
            result.mirror_mask[i / 32] |= std::uint32_t{1} << (i % 32);
            ++result.mirror_count;
        }
        ++result.helper_counts[tag];
        --result.remaining_counts[tag];
        result.helper_bytes[tag] += bytes;
        result.layer_bytes[i / 512] += bytes;
        ++result.layer_counts[i / 512][tag];
        result.helper_routes += counts[i];
    }
    result.full_coverage = result.tail_counts == std::array<std::int32_t, 2>{};
    return result;
}

std::uint64_t expert_record_checksum(std::span<const std::byte> bytes) {
    if (bytes.empty() || bytes.size() % 8 != 0) {
        throw std::invalid_argument("record checksum needs a nonempty U64 span");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < bytes.size() / 8; ++i) {
        std::uint64_t value = 0;
        std::memcpy(&value, bytes.data() + i * 8, 8);
        value ^= static_cast<std::uint64_t>(i);
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        sum += value ^ (value >> 31);
    }
    return sum;
}
} // namespace ninfer::targets::NINFER_QWEN4_LEAF_NS
