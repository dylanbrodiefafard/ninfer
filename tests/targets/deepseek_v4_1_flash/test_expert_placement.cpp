// Exact DeepSeek-V4.1-Flash expert placement on the compiled counts and real record inventory.
// The optional artifact check reads its directory only, not any tensor payload.

#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_prior.h"

#include "artifact/reader.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ds = ninfer::targets::deepseek_v4_1_flash;

namespace {

constexpr std::size_t kRecords = static_cast<std::size_t>(ds::kLayers) * ds::kExperts;

std::uint64_t bytes_of(std::size_t record) {
    return static_cast<std::uint64_t>(ninfer::ops::iq_expert_record_bytes(
        ds::expert_codecs(static_cast<std::int32_t>(record / ds::kExperts))));
}

void require(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

// The solver's ranking key, recomputed independently from its contract.
std::vector<double> weighted_hits(const ds::HelperPlacementModel& model) {
    std::vector<double> w(kRecords, 0.0);
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(ds::kLayers); ++layer) {
        double total = 0.0;
        for (std::size_t e = 0; e < static_cast<std::size_t>(ds::kExperts); ++e) {
            total += static_cast<double>(ds::kExpertRouteCounts[layer * ds::kExperts + e]);
        }
        for (std::size_t e = 0; e < static_cast<std::size_t>(ds::kExperts); ++e) {
            const std::size_t r = layer * ds::kExperts + e;
            const double q =
                std::min(1.0, ds::kRoutes * static_cast<double>(ds::kExpertRouteCounts[r]) / total);
            for (const auto& round : model.rounds) {
                w[r] += round.weight * (1.0 - std::pow(1.0 - q, round.columns));
            }
        }
    }
    return w;
}

using Inventory = std::array<std::uint64_t, ds::kLayers>;

Inventory record_inventory() {
    const char* path = std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS");
    Inventory result{};
    for (std::size_t layer = 0; layer < result.size(); ++layer) {
        result[layer] = bytes_of(layer * ds::kExperts);
    }
    if (path == nullptr || *path == '\0') { return result; }
    const ninfer::artifact::Reader metadata(path);
    require(metadata.identity() ==
                ninfer::artifact::ArtifactIdentity{"deepseek-v4.1-flash", "gsq-rco-coder"},
            "wrong placement-test artifact identity");
    for (std::size_t layer = 0; layer < result.size(); ++layer) {
        const std::string prefix     = "text/layers/" + std::to_string(layer) + "/routed_experts/";
        std::uint64_t artifact_bytes = 0;
        for (const auto* plane : {"gate_up", "down"}) {
            const auto* desc =
                std::get_if<ninfer::artifact::TensorDescriptor>(metadata.find(prefix + plane));
            require(desc != nullptr && desc->shape.size() == 3 && desc->shape[0] == ds::kExperts &&
                        desc->layout == ninfer::artifact::StorageLayout::IqLaneTilesV1 &&
                        desc->bytes % ds::kExperts == 0,
                    "missing or invalid IQ record plane descriptor");
            artifact_bytes += desc->bytes / ds::kExperts;
        }
        require(artifact_bytes == result[layer],
                "model record size differs from artifact directory");
        result[layer] = artifact_bytes;
    }
    std::puts("  PASS metadata: 80 IQ descriptors, no tensor payload reads");
    return result;
}

void check_pair_ownership(const ds::PairExpertPlacement& pair, const Inventory& inventory) {
    const auto plan  = ds::make_expert_placement_plan(pair);
    const auto table = ds::expert_ownership(plan, 2);
    std::array<std::uint64_t, 3> next_offset{}, durable_bytes{};
    const auto schedules = ds::prefill_schedules(table);
    std::array<std::array<std::uint32_t, 2>, 3> next_request{};
    for (std::size_t layer = 0; layer < inventory.size(); ++layer) {
        std::array<bool, 2> present{};
        for (std::size_t expert = 0; expert < ds::kExperts; ++expert) {
            const auto r     = layer * ds::kExperts + expert;
            const auto owner = static_cast<std::size_t>(pair.tiers[r]);
            const auto word  = layer * ds::ExpertOwnership::kMaskStrideWords + expert / 32;
            const auto bit   = std::uint32_t{1} << (expert % 32);
            require(table.offsets[r] == next_offset.at(owner),
                    "each address must pack in its own bank");
            next_offset[owner] += inventory[layer];
            durable_bytes[owner] += inventory[layer];
            require(((table.local[word] & bit) != 0) == (owner == 0), "wrong primary mask");
            constexpr auto stride = static_cast<std::size_t>(ds::ExpertOwnership::kMaskStrideWords);
            const auto eligible =
                layer * stride * ninfer::ops::kIqPairEligibilityPlanes + expert / 32;
            for (std::size_t bank = 0; bank < table.banks.size(); ++bank) {
                const auto& b     = table.banks[bank];
                const bool owned  = owner == bank + 1;
                const bool mirror = !pair.mirrors[bank].empty() && pair.mirrors[bank][r];
                require(!mirror || !owned, "copy cannot duplicate its own durable slot");
                if (mirror) { next_offset[bank + 1] += inventory[layer]; }
                require(b.durable[r] == owned, "durable mask must exclude mirrors");
                require(((b.excluded[word] & bit) == 0) == owned,
                        "prefill mask must use durable owners only");
                require(((table.eligibility[eligible + bank * stride] & bit) != 0) == owned &&
                            ((table.eligibility[eligible + (bank + 2) * stride] & bit) != 0) ==
                                mirror,
                        "dispatch eligibility disagrees with durable owner or mirror");
                present[bank] |= owned;
            }
        }
        for (std::size_t bank = 0; bank < table.banks.size(); ++bank) {
            for (std::size_t phase = 0; phase < schedules.size(); ++phase) {
                const bool in_span =
                    phase == 0 || ((layer < ds::kDecoderFirstLayer) == (phase == 1));
                const auto expected = in_span && present[bank]
                                          ? static_cast<std::int32_t>(next_request[phase][bank]++)
                                          : ds::PrefillSchedule::kNoRequest;
                require(schedules[phase].requests[bank][layer] == expected,
                        "wrong per-bank span-local prefill index");
            }
        }
    }
    require(durable_bytes == pair.bytes && next_offset[0] == pair.bytes[0] &&
                next_offset[1] == pair.bytes[1] + pair.mirror_bytes[0] &&
                next_offset[2] == pair.bytes[2] + pair.mirror_bytes[1],
            "wrong packed durable or mirror byte extent");
    for (std::size_t phase = 0; phase < schedules.size(); ++phase) {
        require(schedules[phase].counts == next_request[phase], "wrong span prefill round size");
    }
}

void check_sparse_pair_ownership(const Inventory& inventory) {
    // Hot spans 0/2/19 and Cold 1/2/20/39. Cold alone owns decoder records, despite a Hot mirror.
    using Tier = ds::PairExpertTier;
    ds::PairExpertPlacement pair{.tiers = std::vector(kRecords, Tier::Primary), .bytes = {}};
    pair.tiers[31]                   = Tier::Hot;
    pair.tiers[ds::kExperts + 32]    = Tier::Cold;
    pair.tiers[2 * ds::kExperts]     = Tier::Cold;
    pair.tiers[3 * ds::kExperts - 1] = Tier::Hot;
    pair.tiers[19 * ds::kExperts]    = Tier::Hot;
    pair.tiers[20 * ds::kExperts]    = Tier::Cold;
    pair.tiers.back()                = Tier::Cold;
    pair.mirrors[0].resize(kRecords);
    pair.mirrors[0].back() = true;
    pair.mirror_bytes[0]   = inventory.back();
    for (std::size_t r = 0; r < kRecords; ++r) {
        pair.bytes.at(static_cast<std::size_t>(pair.tiers[r])) += inventory[r / ds::kExperts];
    }
    check_pair_ownership(pair, inventory);
    const auto ownership = ds::expert_ownership(ds::make_expert_placement_plan(pair), 2);
    // A mixed layer: repeated records across columns, a local-only column and one column
    // reaching only the hot bank. Check packet selectors and absent-add inputs together.
    constexpr std::size_t layer = 2;
    constexpr std::array<std::array<std::uint32_t, ds::kRoutes>, 4> columns{
        {{0, 191, 1, 2, 3, 4}, {1, 2, 3, 4, 5, 6}, {191, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5}}};
    constexpr std::array<std::array<bool, 2>, columns.size()> expected{
        {{true, true}, {false, false}, {true, false}, {false, true}}};
    for (std::size_t col = 0; col < columns.size(); ++col) {
        std::array<bool, 2> joins{};
        for (const auto expert : columns[col]) {
            const auto word = layer * ds::ExpertOwnership::kMaskStrideWords + expert / 32;
            const auto bit  = std::uint32_t{1} << (expert % 32);
            const std::array selected{(ownership.local[word] & bit) != 0,
                                      (ownership.banks[0].excluded[word] & bit) == 0,
                                      (ownership.banks[1].excluded[word] & bit) == 0};
            require(
                std::ranges::count(selected, true) == 1 &&
                    selected[static_cast<std::size_t>(pair.tiers[layer * ds::kExperts + expert])],
                "routed column record must have exactly one serving side");
            joins[0] |= selected[1];
            joins[1] |= selected[2];
        }
        require(joins == expected[col], "partial presence must match each bank's column routes");
    }
    pair.mirrors[0].clear();
    pair.mirror_bytes[0] = 0;
    for (std::size_t l : {20U, 39U}) {
        pair.tiers[l == 20 ? l * ds::kExperts : kRecords - 1] = Tier::Primary;
        pair.bytes[0] += inventory[l];
        pair.bytes[2] -= inventory[l];
    }
    check_pair_ownership(pair, inventory); // Neither bank participates in the decoder span.
}

void check_pair(const Inventory& inventory, const std::array<std::uint64_t, 3>& budgets,
                const ds::PairExpertPlacementModel& model = {}) {
    const auto plan = ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets, model);
    require(plan.tiers.size() == kRecords, "pair covers every record");
    std::array<std::uint64_t, 3> bytes{};
    for (std::size_t r = 0; r < kRecords; ++r) {
        bytes.at(static_cast<std::size_t>(plan.tiers[r])) += inventory[r / ds::kExperts];
    }
    require(bytes == plan.bytes && bytes[1] != 0 && bytes[2] != 0,
            "pair bank byte totals differ or a helper is empty");
    for (std::size_t side = 0; side < bytes.size(); ++side) {
        require(bytes[side] <= budgets[side], "pair exceeded a usable byte budget");
    }
    check_pair_ownership(plan, inventory);
}

void check_calibrated_pair(const Inventory& inventory) {
    const auto keep = std::as_bytes(std::span{ds::kExpertKeep1214});
    require(std::ranges::equal(ds::expert_route_prior(ds::Checkpoint::V1017, keep, "native"),
                               ds::kExpertRouteCounts),
            "1017 must keep its byte-exact served counts regardless of keep provenance");
    auto other_keep = ds::kExpertKeep1214;
    std::swap(other_keep[0], other_keep[1]);
    const auto unmatched = ds::expert_route_prior(ds::Checkpoint::V1214,
                                                  std::as_bytes(std::span{other_keep}), "native");
    require(unmatched.size() == kRecords &&
                std::ranges::all_of(unmatched, [](auto count) { return count == 1; }),
            "unmatched 1214 packed order must use uniform counts");
    require(std::ranges::equal(ds::expert_route_prior(ds::Checkpoint::V1214, keep, "code"),
                               ds::kExpertRouteCounts1214),
            "matched code keep must retain its teacher-forced prior");
    const auto counts = ds::expert_route_prior(ds::Checkpoint::V1214, keep, "cal1");
    require(std::ranges::equal(counts, ds::kIncumbentRouteCounts1214),
            "matched 1214 keep order must use the assistant-generated prior");
    constexpr std::uint64_t kGeneratedPositions = 185'418;
    constexpr auto kLayerLookups                = 6 * kGeneratedPositions;
    const auto total_lookups                    = kLayerLookups * inventory.size();
    for (std::size_t layer = 0; layer < inventory.size(); ++layer) {
        const auto row = counts.subspan(layer * ds::kExperts, ds::kExperts);
        require(std::accumulate(row.begin(), row.end(), std::uint64_t{0}) == kLayerLookups &&
                    std::ranges::min(row) != std::ranges::max(row),
                "each 1214 layer needs six lookups per position and nonuniform counts");
    }
    constexpr std::array<std::uint64_t, 3> budgets{15'530'000'000, 32'800'000'000, 32'800'000'000};
    const auto plan =
        ds::plan_iq_helper_pair(counts, budgets, {}, ds::ExpertPairPlacementMode::RankedMirrors);
    check_pair_ownership(plan, inventory);
    std::array<std::size_t, 3> records{};
    std::array<std::uint64_t, 3> hits{};
    for (std::size_t r = 0; r < counts.size(); ++r) {
        const auto side = static_cast<std::size_t>(plan.tiers[r]);
        ++records.at(side);
        hits.at(side) += counts[r];
    }
    for (std::size_t side = 0; side < records.size(); ++side) {
        const auto mirror_bytes = side == 0 ? 0 : plan.mirror_bytes[side - 1];
        require(records[side] > 0 && plan.bytes[side] + mirror_bytes <= budgets[side],
                "1214 ranked mirrors must fit the ranked pair without an empty side");
        std::printf("    1214 side %zu: %zu records, %.3f GB durable, %.3f GB mirrors, "
                    "%.2f%% of assistant-generated lookups\n",
                    side, records[side], static_cast<double>(plan.bytes[side]) * 1e-9,
                    static_cast<double>(mirror_bytes) * 1e-9,
                    100.0 * static_cast<double>(hits[side]) / static_cast<double>(total_lookups));
    }
}

void check_pairs(const Inventory& inventory) {
    check_pair(inventory, {9'500'000'000, 31'000'000'000, 26'000'000'000});
    ds::PairExpertPlacementModel slow;
    slow.cold.link_bytes_per_second = 1e9;
    check_pair(inventory, {16'800'000'000, 32'800'000'000, 32'800'000'000}, slow);
    // Aggregate budget equals the inventory, but packed records cannot fit these exact limits.
    // Also reject sufficient total capacity with one explicitly requested bank empty.
    for (const auto& budgets :
         {std::array<std::uint64_t, 3>{9'500'000'000, 31'000'000'000, 25'536'695'040},
          std::array<std::uint64_t, 3>{40'000'000'000, 40'000'000'000, 0}}) {
        bool refused = false;
        try {
            (void)ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets);
        } catch (const std::invalid_argument&) { refused = true; }
        require(refused, "pair silently admitted a host tail or empty bank");
    }
}

void check_interleaved_pair(const Inventory& inventory) {
    using Mode = ds::ExpertPairPlacementMode;
    using Tier = ds::PairExpertTier;
    constexpr std::array<std::uint64_t, 3> budgets{15'530'000'000, 32'800'000'000, 32'800'000'000};
    const auto band = ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets);
    const auto interleave =
        ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets, {}, Mode::Interleaved);
    const auto mirrors =
        ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets, {}, Mode::SymmetricMirrors);
    require(interleave.tiers == mirrors.tiers && interleave.bytes == mirrors.bytes &&
                interleave.mirrors[0].empty() && interleave.mirrors[1].empty(),
            "the interleaved control differs in durable placement");
    const auto ranks = weighted_hits({});
    std::vector<std::size_t> sorted(kRecords);
    std::iota(sorted.begin(), sorted.end(), std::size_t{0});
    std::ranges::stable_sort(sorted, [&](auto a, auto b) { return ranks[a] > ranks[b]; });
    std::array<std::uint64_t, 3> used{};
    for (const auto r : sorted) {
        const auto bytes = inventory[r / ds::kExperts];
        if (band.tiers[r] == Tier::Primary) {
            require(mirrors.tiers[r] == Tier::Primary, "interleave must preserve the primary set");
            used[0] += bytes;
            continue;
        }
        const auto bank = static_cast<std::size_t>(mirrors.tiers[r]);
        require(bank != 0 && bytes <= budgets[bank] - used[bank], "invalid remote bank assignment");
        const auto other = 3 - bank;
        require(used[bank] < used[other] || (used[bank] == used[other] && bank == 1) ||
                    bytes > budgets[other] - used[other],
                "remote record did not choose the less occupied fitting bank");
        used[bank] += bytes;
    }
    for (std::size_t bank = 0; bank < mirrors.mirrors.size(); ++bank) {
        const auto slack    = budgets[bank + 1] - used[bank + 1];
        std::uint64_t bytes = 0;
        for (const auto r : sorted) {
            const auto size     = inventory[r / ds::kExperts];
            const bool peer     = static_cast<std::size_t>(mirrors.tiers[r]) == 2 - bank;
            const bool expected = peer && size <= slack - bytes;
            require(mirrors.mirrors[bank][r] == expected,
                    "adaptive mirrors must select the peer's hottest fitting records");
            if (expected) { bytes += size; }
        }
        require(bytes != 0 && bytes == mirrors.mirror_bytes[bank],
                "mirrors must seed on both banks");
    }
    check_pair_ownership(interleave, inventory);
    check_pair_ownership(mirrors, inventory);
}

// The modelled busy seconds of one helper in one layer for a round of `columns`, evaluated from the
// records it holds.
double helper_busy_seconds(const ds::PairExpertPlacementModel::Helper& helper,
                           const std::vector<double>& column_probability, std::uint64_t bytes,
                           double columns) {
    double reads = 0.0, miss = 1.0;
    for (const double q : column_probability) {
        reads += 1.0 - std::pow(1.0 - q, columns);
        miss *= 1.0 - q;
    }
    return reads * static_cast<double>(bytes) / helper.read_bytes_per_second +
           (1.0 - std::pow(miss, columns)) * helper.exchange_seconds +
           columns * (1.0 - miss) * ds::kIqHelperColumnWireBytes / helper.link_bytes_per_second;
}

void check_layer_balanced_pair(const Inventory& inventory) {
    using Mode = ds::ExpertPairPlacementMode;
    using Tier = ds::PairExpertTier;
    // The production links: Gen4 x8 primary and Hot, Gen4 x4 Cold.
    ds::PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = 13e9;
    model.hot.link_bytes_per_second     = 13e9;
    // 0.2 GB of joint helper space beyond the durable records, close to the 1214 pack's margin.
    const auto total = std::accumulate(inventory.begin(), inventory.end(), std::uint64_t{0},
                                       [](auto sum, auto b) { return sum + b * ds::kExperts; });
    const std::uint64_t primary = 17'600'000'000;
    const std::uint64_t helper  = (total - primary + 200'000'000) / 2;
    const std::array<std::uint64_t, 3> budgets{primary, helper, helper};
    const auto ranked =
        ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets, model, Mode::RankedMirrors);
    const auto plan =
        ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets, model, Mode::LayerBalanced);
    check_pair_ownership(plan, inventory);
    const auto ranks = weighted_hits({});
    std::vector<std::size_t> sorted(kRecords);
    std::iota(sorted.begin(), sorted.end(), std::size_t{0});
    std::ranges::stable_sort(sorted, [&](auto a, auto b) { return ranks[a] > ranks[b]; });
    const auto probability = [](std::size_t r) {
        const auto layer   = std::span(ds::kExpertRouteCounts)
                                 .subspan(r / ds::kExperts * ds::kExperts, ds::kExperts);
        const auto lookups = std::accumulate(layer.begin(), layer.end(), std::uint64_t{0});
        return std::min(1.0, ds::kRoutes * static_cast<double>(ds::kExpertRouteCounts[r]) /
                                 static_cast<double>(lookups));
    };
    const std::array helpers{model.hot, model.cold};
    const auto weighted_seconds = [&](std::size_t bank, const std::vector<double>& held,
                                      std::uint64_t bytes) {
        double seconds = 0.0;
        for (const auto& round : model.rounds) {
            seconds +=
                round.weight * helper_busy_seconds(helpers[bank], held, bytes, round.columns);
        }
        return seconds;
    };
    std::array<std::array<std::vector<double>, 2>, ds::kLayers> held;
    std::array<std::uint64_t, 3> used{};
    for (const auto r : sorted) {
        const auto layer = r / ds::kExperts;
        const auto bytes = inventory[layer];
        const auto side  = static_cast<std::size_t>(plan.tiers[r]);
        require((side == 0) == (ranked.tiers[r] == Tier::Primary),
                "the layer split must keep the ranked primary set");
        if (side != 0) {
            std::array<double, 2> seconds{};
            for (std::size_t bank = 0; bank < seconds.size(); ++bank) {
                auto with_record = held[layer][bank];
                with_record.push_back(probability(r));
                seconds[bank] = weighted_seconds(bank, with_record, bytes);
            }
            const auto bank       = side - 1;
            constexpr double kTie = 1.0 + 1e-9;
            require(seconds[bank] <= seconds[1 - bank] * kTie ||
                        bytes > budgets[2 - bank] - used[2 - bank],
                    "a remote record must join the less busy fitting helper of its layer");
            held[layer][bank].push_back(probability(r));
        }
        used[side] += bytes;
        require(used[side] <= budgets[side], "the layer split exceeded a byte budget");
    }
    require(used == plan.bytes, "layer split byte totals differ");
    for (std::size_t bank = 0; bank < plan.mirrors.size(); ++bank) {
        require(plan.bytes[bank + 1] + plan.mirror_bytes[bank] <= budgets[bank + 1],
                "copies exceed the space the durable records leave");
    }
    // Both helpers serve every layer, and the slower one finishes sooner at drafting widths.
    for (const double columns : {4.0, 12.0, 16.0, 36.0}) {
        std::array<double, 2> slower{};
        for (std::size_t layer = 0; layer < inventory.size(); ++layer) {
            for (std::size_t map = 0; map < slower.size(); ++map) {
                const auto& tiers = map == 0 ? ranked.tiers : plan.tiers;
                double seconds    = 0.0;
                for (std::size_t bank = 0; bank < helpers.size(); ++bank) {
                    std::vector<double> records;
                    for (std::size_t e = 0; e < ds::kExperts; ++e) {
                        const auto r = layer * ds::kExperts + e;
                        if (static_cast<std::size_t>(tiers[r]) == bank + 1) {
                            records.push_back(probability(r));
                        }
                    }
                    require(map == 0 || !records.empty(), "a layer leaves one helper idle");
                    seconds = std::max(seconds, helper_busy_seconds(helpers[bank], records,
                                                                    inventory[layer], columns));
                }
                slower[map] += seconds;
            }
        }
        require(slower[1] < slower[0], "the layer split must shorten the slower helper's work");
        std::printf(
            "    T=%-2.0f slower helper, 40 layers: ranked %.2f ms, layer-balanced %.2f ms\n",
            columns, slower[0] * 1e3, slower[1] * 1e3);
    }
}

void check_ranked_mirrors(const Inventory& inventory) {
    using Mode = ds::ExpertPairPlacementMode;
    // Replay on the production pair left 17,624,217,600 primary bytes at 2.99M
    // tokens, 8 MiB more than at 3.0M. At 2.97M credit only one more such step:
    // the 312 fewer pages free ~17.8 MB of payload before CUDA allocation rounding.
    constexpr std::uint64_t kReplayPrimaryBudget = 17'624'217'600 + (std::uint64_t{8} << 20);
    constexpr std::uint64_t kControlMapBytes     = 17'626'152'960;
    constexpr std::array<std::uint64_t, 3> budgets{kReplayPrimaryBudget, 32'800'000'000,
                                                   32'800'000'000};
    require(kControlMapBytes <= budgets[0], "production control map exceeds the 2.97M budget");
    const auto band = ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets);
    const auto plan =
        ds::plan_iq_helper_pair(ds::kExpertRouteCounts, budgets, {}, Mode::RankedMirrors);
    require(plan.tiers == band.tiers && plan.bytes == band.bytes,
            "static copies must not move durable owners or change prefill routing");
    require(plan.bytes[0] <= budgets[0], "S31 static map exceeds the 2.97M replay budget");
    auto density = weighted_hits({});
    std::vector<std::size_t> sorted(kRecords);
    std::iota(sorted.begin(), sorted.end(), std::size_t{0});
    const ds::PairExpertPlacementModel model;
    for (const auto r : sorted) {
        const auto owner  = band.tiers[r];
        const auto bytes  = static_cast<double>(bytes_of(r));
        const auto helper = owner == ds::PairExpertTier::Hot ? model.hot : model.cold;
        const double seconds =
            owner == ds::PairExpertTier::Primary
                ? bytes / model.primary_read_bytes_per_second
                : bytes / helper.read_bytes_per_second +
                      ds::kIqHelperColumnWireBytes / helper.link_bytes_per_second;
        density[r] *= seconds / bytes;
    }
    std::ranges::stable_sort(sorted, [&](auto a, auto b) { return density[a] > density[b]; });
    bool primary_copied = false, cold_copied_to_hot = false;
    for (std::size_t bank = 0; bank < plan.mirrors.size(); ++bank) {
        auto remaining = budgets[bank + 1] - plan.bytes[bank + 1];
        for (const auto r : sorted) {
            const auto owner = static_cast<std::size_t>(plan.tiers[r]);
            const auto bytes = inventory[r / ds::kExperts];
            const bool copy  = owner != bank + 1 && bytes <= remaining;
            require(copy == plan.mirrors[bank][r], "wrong hottest-fitting packed record");
            if (!copy) { continue; }
            remaining -= bytes;
            primary_copied |= owner == 0;
            cold_copied_to_hot |= owner == 2 && bank == 0;
        }
        require(remaining < *std::ranges::min_element(inventory),
                "static mirrors left usable bank space");
        std::array<std::size_t, 3> sources{};
        for (std::size_t r = 0; r < kRecords; ++r) {
            if (plan.mirrors[bank][r]) { ++sources[static_cast<std::size_t>(plan.tiers[r])]; }
        }
        std::printf("  pair %s: durable %lluB, mirrors %lluB (P=%zu/H=%zu/C=%zu), unused %lluB\n",
                    bank == 0 ? "hot" : "cold",
                    static_cast<unsigned long long>(plan.bytes[bank + 1]),
                    static_cast<unsigned long long>(plan.mirror_bytes[bank]), sources[0],
                    sources[1], sources[2], static_cast<unsigned long long>(remaining));
    }
    require(primary_copied && cold_copied_to_hot,
            "startup must stock both kinds of hot-bank copies");
    check_pair_ownership(plan, inventory);
}

#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
void check_link_rates() {
    using ninfer::targets::ExpertHelperRoleAssignment;
    using ninfer::targets::PciLinkPath;
    const PciLinkPath primary{{{"0000:01:00.0", 320, 16}, {"0000:00:01.1", 320, 8}}};
    const ExpertHelperRoleAssignment roles{
        .hot           = 1,
        .paths         = {PciLinkPath{{{"0000:13:00.0", 320, 16}, {"0000:04:08.0", 160, 8}}},
                          PciLinkPath{{{"0000:2c:00.0", 320, 16}, {"0000:00:01.3", 320, 16}}}},
        .shared_uplink = false};
    const auto model = ds::PairExpertPlacementModel::for_links(primary, roles);
    require(model.primary_link_bytes_per_second == 26e9 &&
                model.hot.link_bytes_per_second == 52e9 && model.cold.link_bytes_per_second == 13e9,
            "pair wire model did not use the resolved role order and the path bottlenecks");
}
#endif

void check_legacy_ownership(const ds::ExpertPlacementPlan& plan, std::size_t helper_count) {
    const auto table = ds::expert_ownership(plan, helper_count);
    std::array<std::uint64_t, 3> next_offset{};
    for (std::size_t r = 0; r < kRecords; ++r) {
        const auto expert = r % ds::kExperts;
        const auto word   = r / ds::kExperts * ds::ExpertOwnership::kMaskStrideWords + expert / 32;
        const auto bit    = std::uint32_t{1} << (expert % 32);
        const bool remote = plan.tiers[r] == ds::ExpertTier::Helper;
        require(((table.local[word] & bit) != 0) == !remote,
                "one-helper or helper-off local mask changed");
        const auto tier = static_cast<std::size_t>(plan.tiers[r]);
        require(next_offset.at(tier) == table.offsets[r], "legacy packed offsets changed");
        next_offset[tier] += bytes_of(r);
        if (helper_count != 0) {
            require(table.banks.front().durable[r] == remote,
                    "one-helper upload selection changed");
        }
    }
    if (helper_count != 0) {
        const auto full = ds::prefill_schedules(table).front();
        require(full.counts.front() == ds::kLayers, "one-helper prefill must send every layer");
        for (std::int32_t layer = 0; layer < ds::kLayers; ++layer) {
            require(full.requests.front()[static_cast<std::size_t>(layer)] == layer,
                    "one-helper prefill request index changed");
        }
    }
}

void check_helper_plan(std::uint64_t device_budget, std::uint64_t helper_budget) {
    const ds::HelperPlacementModel model;
    const ds::ExpertPlacementPlan plan = ds::plan_helper_expert_placement(
        ds::kExpertRouteCounts, device_budget, helper_budget, model);
    require(plan.tiers.size() == kRecords, "plan covers every record");
    check_legacy_ownership(plan, plan.helper_bytes != 0 ? 1 : 0);
    std::uint64_t device = 0, helper = 0, host = 0, all = 0;
    for (std::size_t r = 0; r < kRecords; ++r) {
        all += bytes_of(r);
        switch (plan.tiers[r]) {
        case ds::ExpertTier::Device:
            device += bytes_of(r);
            break;
        case ds::ExpertTier::Helper:
            helper += bytes_of(r);
            break;
        case ds::ExpertTier::Host:
            host += bytes_of(r);
            break;
        case ds::ExpertTier::ColdHelper:
            throw std::runtime_error("one-helper plan admitted a cold record");
        }
    }
    require(device == plan.device_bytes && helper == plan.helper_bytes && host == plan.host_bytes,
            "tier byte totals");
    require(device + helper + host == all, "every record placed once");
    require(device <= device_budget && helper <= helper_budget, "budgets respected");
    const std::vector<double> w = weighted_hits(model);
    double coldest_resident = 1e300, hottest_tail = -1.0, hottest_helper = -1.0;
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (plan.tiers[r] == ds::ExpertTier::Host) {
            hottest_tail = std::max(hottest_tail, w[r]);
        } else {
            coldest_resident = std::min(coldest_resident, w[r]);
        }
        if (plan.tiers[r] == ds::ExpertTier::Helper) {
            hottest_helper = std::max(hottest_helper, w[r]);
        }
    }
    // Device records hotter than every helper record form the prefix; the rest is the suffix,
    // which must be no hotter than the coldest helper record.
    double coldest_helper = 1e300;
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (plan.tiers[r] == ds::ExpertTier::Helper) {
            coldest_helper = std::min(coldest_helper, w[r]);
        }
    }
    for (std::size_t r = 0; r < kRecords; ++r) {
        if (plan.tiers[r] != ds::ExpertTier::Device) { continue; }
        require(w[r] >= hottest_helper || w[r] <= coldest_helper,
                "device records are a hottest prefix and a coldest suffix");
    }
    require(hottest_tail <= coldest_resident, "the tail holds the coldest records");
    const auto times = ds::model_helper_placement(plan, ds::kExpertRouteCounts, model);
    std::printf("  PASS budgets %.2f / %.2f GB: device %.2f helper %.2f host %.2f GB\n",
                static_cast<double>(device_budget) * 1e-9,
                static_cast<double>(helper_budget) * 1e-9, static_cast<double>(device) * 1e-9,
                static_cast<double>(helper) * 1e-9, static_cast<double>(host) * 1e-9);
    for (const auto& t : times) {
        std::printf("    C%-2d 5090 %.3f ms helper %.3f ms, lookups %.1f%% / %.1f%% / %.1f%%\n",
                    t.columns, t.device_seconds * 1e3, t.helper_seconds * 1e3, t.device_share * 100,
                    t.helper_share * 100, t.host_share * 100);
    }
}

bool rejects(const auto& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void check_profile_directory(bool wide) {
    ds::ExpertRecordFiles files;
    ds::ExpertPlacementPlan plan;
    std::int32_t first        = 0;
    std::size_t extra_offset  = 0;
    std::uint64_t extra_bytes = 0;
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        constexpr std::array widths{320, 192, 257, 276, 287, 309, 224, 225, 256};
        const auto width  = wide ? widths[layer % widths.size()] : ds::kCodeWidths[layer];
        const auto stride = width <= 224 ? 224 : 320;
        const auto core =
            std::span(ds::kExpertKeep1214).subspan(layer * ds::kExperts).first<ds::kExperts>();
        std::vector<std::int32_t> extra;
        if (wide) {
            for (std::int32_t id = ds::kCheckpointExperts - 1;
                 extra.size() < static_cast<std::size_t>(width - ds::kExperts); --id) {
                if (std::ranges::find(core, id) == core.end()) { extra.push_back(id); }
            }
            std::ranges::reverse(extra);
        } else {
            const auto ids =
                std::span(ds::kCodeExtraIds).subspan(extra_offset, width - ds::kExperts);
            extra.assign(ids.begin(), ids.end());
            extra_offset += extra.size();
        }
        std::vector<std::int32_t> physical(core.begin(), core.end());
        physical.insert(physical.end(), extra.begin(), extra.end());
        auto sorted = physical;
        std::ranges::sort(sorted);
        std::vector<std::int32_t> rows;
        for (std::int32_t row = 0; row < width; ++row) {
            const auto slot = static_cast<std::int32_t>(std::ranges::find(physical, sorted[row]) -
                                                        physical.begin());
            rows.insert(rows.end(), {sorted[row], slot, row});
        }
        auto& active = files.active[layer];
        active       = ds::bind_profile_layer(core, extra, rows, width, first);
        require(active.router_stride == stride,
                "layer must select the smaller fitting router bucket");
        auto swapped = rows;
        std::swap(swapped[1], swapped[4]);
        require(rejects([&] {
                    static_cast<void>(ds::bind_profile_layer(core, extra, swapped, width, first));
                }),
                "swapped router-to-physical binding");
        swapped    = rows;
        swapped[1] = width;
        require(rejects([&] {
                    static_cast<void>(ds::bind_profile_layer(core, extra, swapped, width, first));
                }),
                "out-of-range physical slot");
        if (!extra.empty()) {
            auto duplicate = extra;
            duplicate[0]   = core[0];
            std::ranges::sort(duplicate);
            require(rejects([&] {
                        static_cast<void>(
                            ds::bind_profile_layer(core, duplicate, rows, width, first));
                    }),
                    "duplicate physical ID across core and extra");
        }
        const auto bytes = bytes_of(layer * ds::kExperts);
        extra_bytes += extra.size() * bytes;
        for (const auto& ref : active.records) {
            const bool is_extra = ref.physical_slot >= ds::kExperts;
            require(physical[ref.physical_slot] == ref.source_id &&
                        sorted[ref.router_row] == ref.source_id,
                    "bound tuple preserves source identity across interleaving");
            plan.tiers.push_back(is_extra                 ? ds::ExpertTier::Helper
                                 : ref.physical_slot == 0 ? ds::ExpertTier::ColdHelper
                                                          : ds::ExpertTier::Device);
            (is_extra                 ? plan.helper_bytes
             : ref.physical_slot == 0 ? plan.cold_helper_bytes
                                      : plan.device_bytes) += bytes;
        }
        first += width;
    }
    require(wide || (extra_bytes == 1'499'996'160 && first == 7861 &&
                     extra_offset == ds::kCodeExtraIds.size()),
            "audited stage-one delta extents");
    const auto profile = wide ? "decomp" : "code";
    const auto reserve = wide ? 4'000'000'000ULL : 0ULL;
    const std::array<std::uint64_t, 3> caps{plan.device_bytes, plan.helper_bytes + reserve,
                                            plan.cold_helper_bytes};
    ds::require_profile_capacity(plan, caps, profile, reserve);
    for (std::size_t side = 0; side < caps.size(); ++side) {
        auto short_bank = caps;
        --short_bank[side];
        require(rejects([&] { ds::require_profile_capacity(plan, short_bank, profile, reserve); }),
                "profile must fund all durable records and Hot mirror headroom without spill");
    }
    if (wide) {
        // Keep the aggregate budget tight while withholding most extra space from Hot.
        // Rank the compact rows by source ID to catch linear indexing across variable widths.
        const auto bytes = plan.device_bytes + plan.helper_bytes + plan.cold_helper_bytes;
        const std::array<std::uint64_t, 3> budgets{24'000'000'000, 23'000'000'000,
                                                   bytes - 47'000'000'000 + 300'000'000};
        files.hot_mirror_min_bytes = 100'000'000;
        auto& native               = files.active.front().records.back();
        native.native_slot         = 0;
        std::vector<std::uint64_t> counts;
        for (const auto& layer : files.active) {
            for (const auto& ref : layer.records) {
                counts.push_back(1 + static_cast<std::uint64_t>(ref.source_id));
            }
        }
        const auto distributed = ds::plan_decomp_placement(files, counts, budgets, {});
        ds::require_profile_capacity(distributed, budgets, profile, files.hot_mirror_min_bytes);
        const auto balanced = ds::plan_decomp_placement(files, counts, budgets, {},
                                                        ds::ExpertPairPlacementMode::LayerBalanced);
        ds::require_profile_capacity(balanced, budgets, profile, files.hot_mirror_min_bytes);
        static_cast<void>(ds::expert_ownership(balanced, 2, &files));
        std::size_t moved = 0;
        for (std::size_t r = 0; r < balanced.tiers.size(); ++r) {
            require((balanced.tiers[r] == ds::ExpertTier::Device) ==
                        (distributed.tiers[r] == ds::ExpertTier::Device),
                    "the layer split keeps the wide inventory's primary set");
            moved += static_cast<std::size_t>(balanced.tiers[r] != distributed.tiers[r]);
        }
        require(moved != 0 && balanced.helper_bytes + files.hot_mirror_min_bytes <= budgets[1],
                "the layer split must differ and reserve the Hot mirror floor");
        const auto distribution = ds::expert_ownership(distributed, 2, &files);
        const auto native_row   = static_cast<std::size_t>(native.router_row);
        require(distributed.tiers[native_row] == ds::ExpertTier::Device &&
                    !distributed.mirrors[0][native_row] && !distributed.mirrors[1][native_row],
                "source MXFP4 is primary-local and never enters an IQ helper bank");
        constexpr auto native_bytes = ninfer::ops::iq_expert_record_bytes(
            {ninfer::ops::IqExpertCodec::Mxfp4, ninfer::ops::IqExpertCodec::Mxfp4});
        require(distributed.device_bytes + distributed.helper_bytes +
                        distributed.cold_helper_bytes ==
                    bytes - bytes_of(0) + native_bytes,
                "durable budgets include the exact source MXFP4 replacement bytes");
        std::array<std::size_t, 3> extras{};
        for (const auto& layer : files.active) {
            for (const auto& ref : layer.records) {
                if (ref.physical_slot < ds::kExperts) { continue; }
                const auto slot = layer.active_offset + ref.router_row;
                const bool hot  = distribution.banks[0].durable[slot];
                const bool cold = distribution.banks[1].durable[slot];
                ++extras[hot ? 1 : cold ? 2 : 0];
            }
        }
        require(std::ranges::all_of(extras, [](auto n) { return n != 0; }),
                "active extras use all three devices when Hot is constrained");
        auto short_budgets = budgets;
        short_budgets[2] -= 303'000'000;
        require(rejects([&] {
                    static_cast<void>(ds::plan_decomp_placement(files, counts, short_budgets, {}));
                }),
                "underfunded wide inventory cannot spill to the host");
        native.native_slot = -1;
    }
    const auto owner = ds::expert_ownership(plan, 2, &files);
    for (const auto& layer : files.active) {
        for (const auto& ref : layer.records) {
            const auto slot        = layer.active_offset + ref.router_row;
            const auto layer_index = static_cast<std::size_t>(&layer - files.active.data());
            const auto row         = static_cast<std::size_t>(ref.router_row);
            const auto word        = layer_index * ds::ExpertOwnership::kMaskStrideWords + row / 32;
            const auto bit         = std::uint32_t{1} << (row % 32);
            const bool hot         = ref.physical_slot >= ds::kExperts;
            const bool cold        = ref.physical_slot == 0;
            require(owner.banks[0].durable[slot] == hot && owner.banks[1].durable[slot] == cold &&
                        ((owner.banks[0].excluded[word] & bit) == 0) == hot &&
                        ((owner.banks[1].excluded[word] & bit) == 0) == cold &&
                        ((owner.local[word] & bit) != 0) == (!hot && !cold),
                    "compact ownership and all mask words use the router row");
        }
    }
}

void check_mixed_placement() {
    using ninfer::ops::IqExpertCodec;
    constexpr std::uint64_t gate_iq1 = 5'160'960, down_iq1 = 2'580'480;
    constexpr std::uint64_t down_iq2xs  = 3'409'920;
    constexpr std::uint64_t gate_native = 12'533'760, down_native = 6'266'880;
    constexpr auto native_bytes     = gate_native + down_native;
    constexpr std::int32_t width    = 320;
    constexpr std::size_t alternate = width - 2;
    ds::ExpertRecordFiles files;
    files.profile       = "decomp";
    files.helper_codecs = {true, true, true, false, false};
    files.mixed_layers.emplace();
    auto& active         = files.active.front();
    active.router_stride = width;
    auto& records        = files.mixed_layers->front();
    std::vector<std::uint64_t> counts(width, 100);
    std::vector<std::uint64_t> sizes(width, gate_iq1 + down_iq1);
    sizes[alternate]  = gate_iq1 + down_iq2xs;
    sizes.back()      = native_bytes;
    counts[alternate] = 10'000;
    for (std::int32_t row = 0; row < width; ++row) {
        active.records.push_back({row, row, row});
        if (row == width - 1) {
            records.push_back(
                {{0, gate_native}, {0, down_native}, {IqExpertCodec::Mxfp4, IqExpertCodec::Mxfp4}});
        } else if (row == static_cast<std::int32_t>(alternate)) {
            records.push_back(
                {{0, gate_iq1}, {0, down_iq2xs}, {IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xs}});
        } else {
            records.push_back(
                {{0, gate_iq1}, {0, down_iq1}, {IqExpertCodec::Iq1M, IqExpertCodec::Iq1M}});
        }
    }
    for (auto& layer : std::span(files.active).subspan(1)) { layer.active_offset = width; }
    const auto iq_bytes        = std::accumulate(sizes.begin(), sizes.end() - 1, std::uint64_t{0});
    files.hot_mirror_min_bytes = 2 * sizes[alternate];
    const auto bank            = iq_bytes - 3 * sizes[alternate];
    const std::array budgets{native_bytes, bank + files.hot_mirror_min_bytes, bank};
    ds::PairExpertPlacementModel model;
    model.mixed_projection_launch_seconds.fill(0);
    model.mixed_helper_epilogue_launch_seconds.fill(0);
    const auto uncharged = ds::plan_decomp_placement(files, counts, budgets, model);
    require(uncharged.mirrors[0][alternate] || uncharged.mirrors[1][alternate],
            "a hot mixed record should be eligible when the destination's new class is free");
    model.mixed_helper_epilogue_launch_seconds.fill(0.5e-3);
    const auto plan = ds::plan_decomp_placement(files, counts, budgets, model);
    require(!plan.mirrors[0][alternate] && !plan.mirrors[1][alternate],
            "a mirror cannot open a class whose fixed cost exceeds its expected relief");
    ds::require_profile_capacity(plan, budgets, files.profile, files.hot_mirror_min_bytes);
    const auto owner = ds::expert_ownership(plan, 2, &files);
    std::array<std::uint64_t, 3> durable{}, packed{};
    std::array<std::uint64_t, 2> mirrors{};
    for (std::size_t row = 0; row < sizes.size(); ++row) {
        const auto tier = plan.tiers[row];
        const auto side = tier == ds::ExpertTier::Device   ? 0
                          : tier == ds::ExpertTier::Helper ? 1
                                                           : 2;
        require(tier != ds::ExpertTier::Host && (side == 0) == (row == sizes.size() - 1),
                "mixed placement must pin native records and cannot spill to host");
        require(owner.offsets[row] == packed.at(side),
                "typed record bytes must set durable offsets");
        durable.at(side) += sizes[row];
        packed.at(side) += sizes[row];
        for (std::size_t dst = 0; dst < mirrors.size(); ++dst) {
            if (plan.mirrors[dst][row]) {
                require(dst + 1 != static_cast<std::size_t>(side) && row != sizes.size() - 1,
                        "a mixed mirror must be a remote IQ copy");
                mirrors[dst] += sizes[row];
                packed[dst + 1] += sizes[row];
            }
        }
    }
    require(durable == std::array{plan.device_bytes, plan.helper_bytes, plan.cold_helper_bytes} &&
                mirrors == plan.mirror_bytes,
            "mixed placement's exact durable and copied bytes must reconcile");
    auto short_primary = budgets;
    --short_primary[0];
    require(rejects([&] {
                static_cast<void>(ds::plan_decomp_placement(files, counts, short_primary, model));
            }),
            "moving a native record to a helper cannot fund the primary");
}

// A typed inventory of 240 records a layer. The first fifteen have an MXFP4 plane (both planes,
// gate and up only, or down only, in turn) and the others cycle through IQ pairs. Planes lie back
// to back by codec pair, as a pack stores its buckets.
struct TypedInventory {
    static constexpr std::size_t kWidth = 240;
    static constexpr std::size_t kMxfp4 = 15;

    ds::ExpertRecordFiles files;
    std::vector<std::uint64_t> counts;

    TypedInventory() {
        using Codec = ninfer::ops::IqExpertCodec;
        constexpr std::array<ninfer::ops::IqExpertCodecPair, 8> pairs{{
            {Codec::Mxfp4, Codec::Mxfp4},
            {Codec::Mxfp4, Codec::Iq2Xs},
            {Codec::Iq2Xs, Codec::Mxfp4},
            {Codec::Iq2Xxs, Codec::Iq1M},
            {Codec::Iq1M, Codec::Iq2Xs},
            {Codec::Iq2Xs, Codec::Iq2Xs},
            {Codec::Iq1M, Codec::Iq1M},
            {Codec::Iq2Xxs, Codec::Iq2Xs},
        }};
        files.profile              = "decomp";
        files.hot_mirror_min_bytes = 0;
        files.mixed_layers.emplace();
        std::uint64_t offset = 4096;
        for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
            auto& active         = files.active[layer];
            active.active_offset = static_cast<std::int32_t>(layer * kWidth);
            active.router_stride = 320;
            auto& records        = files.mixed_layers->at(layer);
            records.resize(kWidth);
            for (std::size_t p = 0; p < pairs.size(); ++p) {
                const auto gate = static_cast<std::uint64_t>(
                    ninfer::ops::iq_gate_up_plane_bytes(pairs[p].gate_up));
                const auto down =
                    static_cast<std::uint64_t>(ninfer::ops::iq_down_plane_bytes(pairs[p].down));
                const bool mxfp4       = p < 3;
                const auto members     = mxfp4 ? kMxfp4 / 3 : (kWidth - kMxfp4) / 5;
                const std::size_t base = mxfp4 ? p : kMxfp4 + p - 3;
                for (std::size_t i = 0; i < members; ++i) {
                    records[base + i * (mxfp4 ? 3 : 5)] = {
                        {offset + i * gate, gate},
                        {offset + members * gate + i * down, down},
                        pairs[p]};
                }
                offset += members * (gate + down);
            }
            for (std::size_t row = 0; row < kWidth; ++row) {
                const auto id = static_cast<std::int32_t>(row);
                active.records.push_back({id, id, id});
                // A Zipf-like tail whose hot rows differ by layer and cover every codec pair.
                counts.push_back(1'000'000 / (1 + (row * 77 + layer * 31) % kWidth));
            }
        }
    }

    // The typed records of every layer, which the constructor always creates.
    [[nodiscard]] const auto& layers() const {
        if (!files.mixed_layers) { throw std::logic_error("typed inventory without records"); }
        return *files.mixed_layers;
    }

    [[nodiscard]] std::uint64_t bytes(std::size_t slot) const {
        const auto& file = layers().at(slot / kWidth).at(slot % kWidth);
        return file.gate_up.bytes + file.down.bytes;
    }

    [[nodiscard]] bool has_mxfp4(std::size_t slot) const {
        const auto pair = layers().at(slot / kWidth).at(slot % kWidth).codecs;
        return pair.gate_up == ninfer::ops::IqExpertCodec::Mxfp4 ||
               pair.down == ninfer::ops::IqExpertCodec::Mxfp4;
    }
};

// Checks that a plan funds and packs every record once at its own encoded size.
void check_typed_ownership(const TypedInventory& inventory, const ds::ExpertPlacementPlan& plan,
                           const std::array<std::uint64_t, 3>& budgets) {
    ds::require_profile_capacity(plan, budgets, "decomp", 0);
    const auto owner = ds::expert_ownership(plan, 2, &inventory.files);
    std::array<std::uint64_t, 3> packed{};
    std::array<std::uint64_t, 3> durable{};
    for (std::size_t slot = 0; slot < plan.tiers.size(); ++slot) {
        const auto tier        = plan.tiers[slot];
        const std::size_t side = tier == ds::ExpertTier::Device   ? 0
                                 : tier == ds::ExpertTier::Helper ? 1
                                                                  : 2;
        const auto bytes       = inventory.bytes(slot);
        require(tier != ds::ExpertTier::Host && owner.offsets[slot] == packed[side],
                "a typed record must follow the encoded bytes of the records before it");
        const auto word = slot / TypedInventory::kWidth * ds::ExpertOwnership::kMaskStrideWords +
                          slot % TypedInventory::kWidth / 32;
        require(((owner.local[word] >> (slot % TypedInventory::kWidth % 32)) & 1U) == (side == 0),
                "the primary's mask must name exactly its own records");
        durable[side] += bytes;
        packed[side] += bytes;
        for (std::size_t bank = 0; bank < plan.mirrors.size(); ++bank) {
            if (!plan.mirrors[bank].empty() && plan.mirrors[bank][slot]) {
                require(bank + 1 != side, "a mirror must be a remote copy");
                packed[bank + 1] += bytes;
            }
        }
    }
    require(durable == std::array{plan.device_bytes, plan.helper_bytes, plan.cold_helper_bytes},
            "typed durable bytes must reconcile");
}

// A separate inventory: layers narrower and wider than the cal1 core, core experts left out, and
// every codec in both planes.
void check_separate_inventory() {
    constexpr std::array<std::int32_t, 6> widths{129, 320, 191, 267, 192, 224};
    ds::ExpertRecordFiles files;
    files.profile = "decomp";
    files.mixed_layers.emplace();
    std::vector<std::uint64_t> counts;
    std::int32_t first        = 0;
    std::uint64_t file_offset = 4096, total = 0;
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        const auto width = widths[layer % widths.size()];
        std::vector<std::int32_t> rows;
        for (std::int32_t row = 0; row < width; ++row) {
            // Ascending source IDs spread over the checkpoint, so each layer omits core experts.
            rows.insert(rows.end(), {row * ds::kCheckpointExperts / width, row, row});
        }
        auto& active = files.active[layer];
        active       = ds::bind_separate_layer(rows, first);
        require(active.router_stride == (width <= 224 ? 224 : 320) &&
                    active.records.size() == static_cast<std::size_t>(width) &&
                    active.active_offset == first,
                "a separate layer keeps its own width in the smaller fitting router bucket");
        const auto core =
            std::span(ds::kExpertKeep1214).subspan(layer * ds::kExperts).first<ds::kExperts>();
        if (width != 320) {
            require(std::ranges::any_of(core,
                                        [&](std::int32_t id) {
                                            return std::ranges::find(
                                                       active.records, id,
                                                       &ds::ExpertReference::source_id) ==
                                                   active.records.end();
                                        }),
                    "the fixture must leave out core experts");
        }
        for (const std::size_t at : {std::size_t{0}, std::size_t{4}, std::size_t{5}}) {
            auto wrong = rows;
            wrong[at] += 2;
            require(rejects([&] { static_cast<void>(ds::bind_separate_layer(wrong, first)); }),
                    "a separate row must hold ascending IDs and its own ordinal");
        }
        for (const auto& row : active.records) {
            const auto pair = ds::kDecompCodecPairs[static_cast<std::size_t>(row.router_row) %
                                                    ds::kDecompCodecPairs.size()];
            const auto gate_up =
                static_cast<std::uint64_t>(ninfer::ops::iq_gate_up_plane_bytes(pair.gate_up));
            const auto down =
                static_cast<std::uint64_t>(ninfer::ops::iq_down_plane_bytes(pair.down));
            files.mixed_layers->at(layer).push_back(
                {{file_offset, gate_up}, {file_offset + gate_up, down}, pair});
            file_offset += gate_up + down;
            total += gate_up + down;
            counts.push_back(1'000'000 / (1 + (static_cast<std::size_t>(row.router_row) * 77) %
                                                  static_cast<std::size_t>(width)));
        }
        first += width;
    }
    const std::vector<std::int32_t> narrow{0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4};
    require(rejects([&] { static_cast<void>(ds::bind_separate_layer(narrow, 0)); }),
            "a layer needs the six experts of one token");
    files.helper_codecs.fill(true);
    const auto bank = total / 3 + 400'000'000;
    const std::array<std::uint64_t, 3> budgets{bank, bank, bank};
    ds::PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = 13e9;
    model.hot.link_bytes_per_second     = 13e9;
    for (const auto mode :
         {ds::ExpertPairPlacementMode::RankedMirrors, ds::ExpertPairPlacementMode::LayerBalanced}) {
        const auto plan = ds::plan_decomp_placement(files, counts, budgets, model, mode);
        ds::require_profile_capacity(plan, budgets, "decomp", 0);
        require(plan.tiers.size() == static_cast<std::size_t>(first) &&
                    plan.device_bytes + plan.helper_bytes + plan.cold_helper_bytes == total,
                "every separate record has one durable owner");
        const auto owner = ds::expert_ownership(plan, 2, &files);
        for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
            const auto base = layer * ds::ExpertOwnership::kMaskStrideWords;
            for (std::size_t row = 0; row < 320; ++row) {
                const auto slot = static_cast<std::size_t>(files.active[layer].active_offset) + row;
                const bool local = row < files.active[layer].records.size() &&
                                   plan.tiers[slot] == ds::ExpertTier::Device;
                require(((owner.local[base + row / 32] >> (row % 32)) & 1U) == local,
                        "the primary's mask names its own records and no padding row");
            }
        }
    }
    const auto upload  = ds::plan_expert_upload(files);
    std::size_t planes = 0;
    for (const auto& run : upload.runs) { planes += run.slots.size(); }
    require(planes == 2 * static_cast<std::size_t>(first),
            "the upload reads both planes of every separate record and no core plane");
    std::printf("  PASS separate inventory of 129 to 320 experts\n");
}

void check_codecs_on_every_card() {
    using Mode = ds::ExpertPairPlacementMode;
    TypedInventory inventory;
    auto& files         = inventory.files;
    std::uint64_t total = 0, mxfp4 = 0;
    for (std::size_t slot = 0; slot < inventory.counts.size(); ++slot) {
        total += inventory.bytes(slot);
        if (inventory.has_mxfp4(slot)) { mxfp4 += inventory.bytes(slot); }
    }
    // The primary holds every MXFP4 record and as many bytes again; the helpers have 0.4 GB each
    // beyond the rest.
    const auto primary = 2 * mxfp4;
    const auto helper  = (total - primary) / 2 + 400'000'000;
    const std::array<std::uint64_t, 3> budgets{primary, helper, helper};
    ds::PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = 13e9;
    model.hot.link_bytes_per_second     = 13e9;
    const auto remote_mxfp4             = [&](const ds::ExpertPlacementPlan& plan) {
        std::size_t owned = 0;
        for (std::size_t slot = 0; slot < plan.tiers.size(); ++slot) {
            owned += static_cast<std::size_t>(inventory.has_mxfp4(slot) &&
                                              plan.tiers[slot] != ds::ExpertTier::Device);
        }
        return owned;
    };
    const auto primary_hits = [&](const ds::ExpertPlacementPlan& plan) {
        std::uint64_t hits = 0;
        for (std::size_t slot = 0; slot < plan.tiers.size(); ++slot) {
            if (plan.tiers[slot] == ds::ExpertTier::Device) { hits += inventory.counts[slot]; }
        }
        return hits;
    };
    for (const auto mode : {Mode::RankedMirrors, Mode::LayerBalanced}) {
        files.primary_pins.clear();
        files.helper_codecs = {true, true, true, false, false};
        const auto fixed = ds::plan_decomp_placement(files, inventory.counts, budgets, model, mode);
        check_typed_ownership(inventory, fixed, budgets);
        require(remote_mxfp4(fixed) == 0,
                "a plane without a helper kernel must keep its record on the primary");
        for (std::size_t slot = 0; slot < inventory.counts.size(); ++slot) {
            require(!inventory.has_mxfp4(slot) ||
                        (!fixed.mirrors[0][slot] && !fixed.mirrors[1][slot]),
                    "a helper cannot copy a record it has no kernel for");
        }

        files.helper_codecs.fill(true);
        const auto free = ds::plan_decomp_placement(files, inventory.counts, budgets, model, mode);
        check_typed_ownership(inventory, free, budgets);
        require(remote_mxfp4(free) > 0 && primary_hits(free) > primary_hits(fixed),
                "rare MXFP4 records must leave primary memory to frequently routed ones");
        require(
            ds::model_decomp_placement(files, free, inventory.counts, model).decode_seconds <
                ds::model_decomp_placement(files, fixed, inventory.counts, model).decode_seconds,
            "unpinned MXFP4 records must not slow the modelled round");

        const auto pinned = static_cast<std::size_t>(
            std::ranges::find_if(free.tiers,
                                 [](auto tier) { return tier != ds::ExpertTier::Device; }) -
            free.tiers.begin());
        files.primary_pins.assign(inventory.counts.size(), false);
        files.primary_pins[pinned] = true;
        const auto kept = ds::plan_decomp_placement(files, inventory.counts, budgets, model, mode);
        check_typed_ownership(inventory, kept, budgets);
        require(kept.tiers[pinned] == ds::ExpertTier::Device,
                "a pinned record must stay on the primary");
    }
    files.primary_pins.clear();
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    const auto plan =
        ds::plan_decomp_placement(files, inventory.counts, budgets, model, Mode::LayerBalanced);
    const auto dispatch = ds::plan_mixed_dispatch(files, plan, model);
    for (std::size_t layer = 0; layer < dispatch.layers.size(); ++layer) {
        const auto& entry = dispatch.layers[layer];
        ninfer::ops::IqCodecCounts gate{};
        bool native = false;
        for (std::size_t row = 0; row < TypedInventory::kWidth; ++row) {
            const auto slot = layer * TypedInventory::kWidth + row;
            const auto pair = inventory.layers().at(layer).at(row).codecs;
            require(dispatch.tags[layer * 320 + row] ==
                        ninfer::ops::iq_expert_codec_tag(pair, dispatch.slots),
                    "every row needs its codec tag");
            if (plan.tiers[slot] != ds::ExpertTier::Device) { continue; }
            ++gate[static_cast<std::size_t>(pair.gate_up)];
            native = native || files.native_record(layer, row);
        }
        require(entry.native == native && (!entry.mixed || entry.gate_up == gate),
                "the primary's launch bounds must count its own planes");
    }
    // One IQ pair with whole MXFP4 records keeps the separate MXFP4 pass only while the primary
    // holds all of them; that pass would otherwise read a helper's record address.
    TypedInventory uniform;
    auto one_pair = uniform.layers();
    for (auto& records : one_pair) {
        const auto iq = records.back();
        for (auto& file : records) {
            if (file.codecs != records.front().codecs) { file = iq; }
        }
    }
    uniform.files.mixed_layers = std::move(one_pair);
    ds::ExpertPlacementPlan owners;
    owners.tiers.assign(uniform.counts.size(), ds::ExpertTier::Device);
    auto layer = ds::plan_mixed_dispatch(uniform.files, owners, model).layers.front();
    require(!layer.mixed && layer.native, "primary-owned MXFP4 records need no mixed schedule");
    owners.tiers.front() = ds::ExpertTier::Helper;
    layer                = ds::plan_mixed_dispatch(uniform.files, owners, model).layers.front();
    require(layer.mixed, "a helper-owned MXFP4 record must rule out the separate pass");
#endif
}

// VQ4B6 in place of IQ1_M gives almost every layer such records, far more than the primary holds.
void check_low_bit_codec_in_bulk() {
    using Codec = ninfer::ops::IqExpertCodec;
    TypedInventory inventory;
    auto& files = inventory.files;
    if (!files.mixed_layers) { throw std::logic_error("typed inventory without records"); }
    for (auto& layer : *files.mixed_layers) {
        for (auto& file : layer) {
            if (file.codecs.gate_up == Codec::Iq1M) {
                file.codecs.gate_up = Codec::Vq4b6;
                file.gate_up.bytes =
                    static_cast<std::uint64_t>(ninfer::ops::iq_gate_up_plane_bytes(Codec::Vq4b6));
            }
            if (file.codecs.down == Codec::Iq1M) {
                file.codecs.down = Codec::Vq4b6;
                file.down.bytes =
                    static_cast<std::uint64_t>(ninfer::ops::iq_down_plane_bytes(Codec::Vq4b6));
            }
        }
    }
    const auto low_bit = [&](std::size_t slot) {
        const auto pair = inventory.layers()
                              .at(slot / TypedInventory::kWidth)
                              .at(slot % TypedInventory::kWidth)
                              .codecs;
        return pair.gate_up == Codec::Vq4b6 || pair.down == Codec::Vq4b6;
    };
    std::uint64_t total = 0, mxfp4 = 0;
    for (std::size_t slot = 0; slot < inventory.counts.size(); ++slot) {
        total += inventory.bytes(slot);
        if (inventory.has_mxfp4(slot)) { mxfp4 += inventory.bytes(slot); }
    }
    const auto helper = (total - 2 * mxfp4) / 2 + 400'000'000;
    const std::array<std::uint64_t, 3> budgets{2 * mxfp4, helper, helper};
    ds::PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = 13e9;
    model.hot.link_bytes_per_second     = 13e9;
    for (const auto mode :
         {ds::ExpertPairPlacementMode::RankedMirrors, ds::ExpertPairPlacementMode::LayerBalanced}) {
        // Only MXFP4 stays on the primary.
        files.helper_codecs.fill(true);
        files.helper_codecs[static_cast<std::size_t>(Codec::Mxfp4)] = false;
        const auto plan = ds::plan_decomp_placement(files, inventory.counts, budgets, model, mode);
        check_typed_ownership(inventory, plan, budgets);
        std::array<std::size_t, 2> owned{};
        for (std::size_t slot = 0; slot < plan.tiers.size(); ++slot) {
            if (!low_bit(slot)) { continue; }
            owned[0] += static_cast<std::size_t>(plan.tiers[slot] == ds::ExpertTier::Helper);
            owned[1] += static_cast<std::size_t>(plan.tiers[slot] == ds::ExpertTier::ColdHelper);
        }
        require(owned[0] > 0 && owned[1] > 0, "both helpers must own VQ4B6 records");

        files.helper_codecs[static_cast<std::size_t>(Codec::Vq4b6)] = false;
        require(rejects([&] {
                    static_cast<void>(
                        ds::plan_decomp_placement(files, inventory.counts, budgets, model, mode));
                }),
                "a pack whose VQ4B6 records may not leave the primary must be refused");
    }
}

// A pack may use as many codecs as the mixed schedule has slots, whichever they are.
void check_codec_slots() {
    using Codec = ninfer::ops::IqExpertCodec;
    TypedInventory inventory;
    auto& files = inventory.files;
    if (!files.mixed_layers) { throw std::logic_error("typed inventory without records"); }
    auto& first          = files.mixed_layers->front();
    constexpr auto kLast = static_cast<Codec>(ninfer::ops::kIqExpertCodecCount - 1);
    for (auto& layer : *files.mixed_layers) {
        for (auto& file : layer) { file.codecs = {Codec::Iq2Xs, Codec::Iq2Xs}; }
    }
    static_assert(ninfer::ops::kIqExpertCodecCount > ninfer::ops::kIqPackCodecs);
    for (std::size_t c = 0; c + 1 < ninfer::ops::kIqPackCodecs; ++c) {
        first.at(c).codecs.gate_up = static_cast<Codec>(c);
    }
    first.back().codecs.down = kLast;
    const auto slots         = files.codec_slots();
    require(slots.find(kLast) < ninfer::ops::kIqPackCodecs, "the last codec needs a slot");
    std::array<bool, ninfer::ops::kIqPackCodecs> taken{};
    for (std::size_t c = 0; c + 1 < ninfer::ops::kIqPackCodecs; ++c) {
        taken.at(slots.find(static_cast<Codec>(c))) = true;
    }
    require(!taken.at(slots.find(kLast)), "two codecs must not share a slot");
    first.at(ninfer::ops::kIqPackCodecs - 1).codecs.gate_up =
        static_cast<Codec>(ninfer::ops::kIqPackCodecs - 1);
    require(rejects([&] { static_cast<void>(files.codec_slots()); }),
            "a pack with more codecs than slots must be refused");
}

// Startup must stream each plane of each record exactly once, to the slot that owns it.
void check_typed_upload() {
    const TypedInventory inventory;
    const auto upload = ds::plan_expert_upload(inventory.files);
    require(upload.runs.size() == upload.ranges.size(), "every range needs its destination");
    std::vector<std::array<int, 2>> seen(inventory.counts.size());
    for (std::size_t i = 0; i < upload.runs.size(); ++i) {
        const auto& run   = upload.runs[i];
        const auto& range = upload.ranges[i];
        for (std::size_t j = 0; j < run.slots.size(); ++j) {
            const auto slot   = run.slots[j];
            const auto& file  = inventory.layers()
                                    .at(slot / TypedInventory::kWidth)
                                    .at(slot % TypedInventory::kWidth);
            const auto& plane = run.down ? file.down : file.gate_up;
            require(range.range.offset + j * range.unit_bytes == plane.offset &&
                        range.unit_bytes == plane.bytes && run.down_offset == file.gate_up.bytes,
                    "a streamed plane must land in its own record");
            ++seen.at(slot).at(run.down ? 1 : 0);
        }
    }
    require(std::ranges::all_of(seen, [](const auto& n) { return n == std::array{1, 1}; }),
            "startup must stream every plane once");
}

void check_legacy_replay_file_ranges() {
    using ninfer::ops::IqExpertCodec;
    constexpr std::uint64_t gate_bytes  = 5'160'960;
    constexpr std::uint64_t down_bytes  = 3'409'920;
    constexpr std::uint64_t native_gate = 12'533'760;
    constexpr std::uint64_t native_down = 6'266'880;
    constexpr std::uint64_t core_gate   = 1UL << 30U;
    constexpr std::uint64_t core_down   = 2UL << 30U;
    constexpr std::uint64_t extra_gate  = 3UL << 30U;
    constexpr std::uint64_t extra_down  = 4UL << 30U;
    constexpr std::uint64_t mxfp4_gate  = 5UL << 30U;
    constexpr std::uint64_t mxfp4_down  = 6UL << 30U;
    constexpr ninfer::ops::IqExpertCodecPair iq{IqExpertCodec::Iq1M, IqExpertCodec::Iq2Xs};
    constexpr ninfer::ops::IqExpertCodecPair mx{IqExpertCodec::Mxfp4, IqExpertCodec::Mxfp4};
    ds::ExpertRecordFiles files;
    files.layers.front() = {
        {core_gate, gate_bytes * ds::kExperts}, {core_down, down_bytes * ds::kExperts}, iq};
    files.extra_layers.front()   = {{extra_gate, 2 * gate_bytes}, {extra_down, 2 * down_bytes}, iq};
    files.native_layers.front()  = {{mxfp4_gate, native_gate}, {mxfp4_down, native_down}, mx};
    files.active.front().records = {
        {12, ds::kExperts, 0},
        {13, ds::kExperts + 1, 1, 0},
        {14, 66, 2},
        {15, ds::kExperts + 2, 3},
    };
    const auto slices = files.layer_records(0);
    require(slices.at(0).gate_up.offset == extra_gate && slices.at(0).down.offset == extra_down,
            "legacy replay must address the first IQ extra");
    require(slices.at(1).gate_up.offset == mxfp4_gate && slices.at(1).down.offset == mxfp4_down &&
                slices.at(1).gate_up.bytes == native_gate && slices.at(1).down.bytes == native_down,
            "legacy replay must select exact native bytes");
    require(slices.at(2).gate_up.offset == core_gate + 66 * gate_bytes &&
                slices.at(2).down.offset == core_down + 66 * down_bytes,
            "legacy replay must follow the original core slot");
    require(slices.at(3).gate_up.offset == extra_gate + gate_bytes &&
                slices.at(3).down.offset == extra_down + down_bytes,
            "legacy IQ extra offsets must skip native overrides");
}

// Writes a counts file and returns the option value that pins it.
std::string pinned(const std::filesystem::path& path, std::string_view content) {
    std::ofstream(path, std::ios::binary) << content;
    std::array<unsigned char, 32> digest{};
    require(EVP_Digest(content.data(), content.size(), digest.data(), nullptr, EVP_sha256(),
                       nullptr) == 1,
            "cannot compute a SHA-256");
    std::string value;
    for (const auto byte : digest) {
        std::array<char, 3> hex{};
        std::snprintf(hex.data(), hex.size(), "%02x", static_cast<unsigned>(byte));
        value += hex.data();
    }
    return value + ":" + path.string();
}

// A counts file is read by source ID in any order, and only with its own SHA-256 and pack.
void check_placement_counts() {
    TypedInventory inventory;
    // The pack lacks the first `layer` experts of each layer, so a source ID is not its row.
    for (std::size_t layer = 0; layer < inventory.files.active.size(); ++layer) {
        for (auto& record : inventory.files.active[layer].records) {
            record.source_id += static_cast<std::int32_t>(layer);
        }
    }
    const auto path  = std::filesystem::temp_directory_path() / "ninfer-placement-counts-test.txt";
    const auto lines = [&](const std::string& skipped) {
        std::string text = "# comment\n\n";
        for (std::size_t layer = inventory.files.active.size(); layer-- > 0;) {
            for (std::size_t row = TypedInventory::kWidth; row-- > 0;) {
                const auto source = layer + row;
                const auto key    = std::to_string(layer) + ":" + std::to_string(source);
                if (key != skipped) {
                    text += key + " " + std::to_string(1000 * layer + source) + "\n";
                }
            }
        }
        return text;
    };
    const auto counts = ds::read_placement_counts(inventory.files, pinned(path, lines("")));
    require(counts.size() == inventory.counts.size(), "a counts file must cover every record");
    for (std::size_t slot = 0; slot < counts.size(); ++slot) {
        const auto layer = slot / TypedInventory::kWidth;
        require(counts[slot] == 1000 * layer + layer + slot % TypedInventory::kWidth,
                "a count must belong to its layer and source ID");
    }
    const auto rejects = [&](const std::string& value, const char* what) {
        try {
            static_cast<void>(ds::read_placement_counts(inventory.files, value));
        } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error(what);
    };
    rejects(pinned(path, lines("7:9")), "an expert without a count must be rejected");
    for (const char* line : {"7:9 1\n", "7:5 1\n", "7:300 1\n", "40:0 1\n", "0:384 1\n", "0:0\n",
                             "0:0 1 \n", "0:0 -1\n", "0 0 1\n", "0:0 1x\n"}) {
        rejects(pinned(path, lines("") + line),
                "a second, foreign or malformed count must be rejected");
    }
    const auto value = pinned(path, lines(""));
    rejects(value.substr(65), "a file without its SHA-256 must be rejected");
    rejects(value.substr(0, 65), "a SHA-256 without a file must be rejected");
    std::ofstream(path, std::ios::app) << "\n";
    rejects(value, "a changed file must be rejected");
    std::filesystem::remove(path);
    rejects(value, "a missing file must be rejected");
}

} // namespace

int main() {
    try {
        const auto keep   = std::as_bytes(std::span{ds::kExpertKeep1214});
        const auto cal1   = ds::expert_route_prior(ds::Checkpoint::V1214, keep, "cal1");
        const auto native = ds::expert_route_prior(ds::Checkpoint::V1214, keep, "native");
        require(cal1.front() == 1076 && std::ranges::equal(cal1, native),
                "cal1 and its native incumbent use the assistant-generated prior");
        check_profile_directory(false);
        check_profile_directory(true);
        check_separate_inventory();
        check_mixed_placement();
        check_codecs_on_every_card();
        check_low_bit_codec_in_bulk();
        check_codec_slots();
        check_placement_counts();
        check_typed_upload();
        check_legacy_replay_file_ranges();
        // The bring-up plan: no helper records.
        const ds::ExpertPlacementPlan bringup =
            ds::plan_expert_placement(ds::kExpertRouteCounts, 10'000'000'000ULL);
        require(bringup.helper_bytes == 0 &&
                    std::none_of(bringup.tiers.begin(), bringup.tiers.end(),
                                 [](ds::ExpertTier t) { return t == ds::ExpertTier::Helper; }),
                "bring-up plan has no helper records");
        check_legacy_ownership(bringup, 0);
        // The S7b layout's 5090 budget with a full R9700 bank, a tight pair and no tail.
        check_helper_plan(9'500'000'000ULL, 31'000'000'000ULL);
        check_helper_plan(2'000'000'000ULL, 2'000'000'000ULL);
        check_helper_plan(40'000'000'000ULL, 40'000'000'000ULL);
        // Budgets that are not record multiples: the split must still fit both.
        check_helper_plan(9'500'000'001ULL, 5'000'003ULL);
        check_helper_plan(3'000'000'007ULL, 12'345'678'901ULL);
        // Zero budgets leave every record in the tail.
        require(ds::plan_helper_expert_placement(ds::kExpertRouteCounts, 0, 0).host_bytes > 0,
                "an all-tail plan");
        const auto inventory = record_inventory();
        check_calibrated_pair(inventory);
        check_ranked_mirrors(inventory);
        check_pairs(inventory);
        check_interleaved_pair(inventory);
        check_layer_balanced_pair(inventory);
        check_sparse_pair_ownership(inventory);
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
        check_link_rates();
#endif
        std::printf("OK expert placement\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expert placement: %s\n", e.what());
        return 1;
    }
}
