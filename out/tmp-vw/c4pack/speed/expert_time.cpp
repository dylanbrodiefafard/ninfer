// Modelled expert time per round of an expert list or a pack, with the server's own placement code.
//
// usage: expert_time COSTS [--plan-measured] [--as BASE] NAME=FILE...
//   FILE   a pack (*.ninfer), or a text list of "layer expert gate_up down" lines
//   COSTS  "side codec gate_up_us down_us" lines; side is 5090 or r9700
// Placement uses the server's compiled factors unless --plan-measured is given. The reported time
// always uses COSTS. --as names a pack or list whose codecs an "unraised" control takes.
#include "expert_time_factors.h"
#include "targets/deepseek_v4_1_flash/impl/load/expert_inventory.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_route_counts_1214_full.h"

#include "artifact/reader.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ds  = ninfer::targets::deepseek_v4_1_flash;
namespace ops = ninfer::ops;

ServiceFactors g_service_factors{};

namespace {

using Costs = std::array<std::array<std::array<double, 2>, ops::kIqExpertCodecCount>, 2>;
constexpr std::array<std::uint64_t, 3> kBudgets{17'592'673'884, 32'473'200'384, 32'473'200'384};
constexpr double kPlanPrimaryRate = 1.2e12, kPlanHelperRate = 0.45e12;

std::size_t codec_index(const std::string& slug) {
    for (std::size_t c = 0; c < ops::kIqExpertCodecCount; ++c) {
        if (ops::kIqExpertCodecs[c].slug == slug) { return c; }
    }
    throw std::runtime_error("unknown codec " + slug);
}

double plane_bytes(std::size_t codec, std::size_t plane) {
    const auto id = static_cast<ops::IqExpertCodec>(codec);
    return static_cast<double>(plane == 0 ? ops::iq_gate_up_plane_bytes(id)
                                          : ops::iq_down_plane_bytes(id));
}

void use_server_factors() {
    for (std::size_t c = 0; c < ops::kIqExpertCodecCount; ++c) {
        g_service_factors[0][c].fill(ops::kIqExpertCodecs[c].primary_service);
        g_service_factors[1][c].fill(ops::kIqExpertCodecs[c].helper_service);
    }
}

void use_costs(const Costs& us) {
    for (std::size_t side = 0; side < 2; ++side) {
        const double rate = side == 0 ? kPlanPrimaryRate : kPlanHelperRate;
        for (std::size_t c = 0; c < ops::kIqExpertCodecCount; ++c) {
            for (std::size_t p = 0; p < 2; ++p) {
                g_service_factors[side][c][p] = us[side][c][p] * 1e-6 * rate / plane_bytes(c, p);
            }
        }
    }
}

Costs read_costs(const char* path) {
    Costs costs{};
    std::ifstream file(path);
    std::string side, codec;
    double gate_up = 0, down = 0;
    std::size_t lines = 0;
    while (file >> side >> codec >> gate_up >> down) {
        costs.at(side == "5090" ? 0 : 1).at(codec_index(codec)) = {gate_up, down};
        ++lines;
    }
    if (lines != 2 * ops::kIqExpertCodecCount) { throw std::runtime_error("incomplete costs"); }
    return costs;
}

ds::ExpertInventory read_list(const std::string& path, std::uint64_t mirror_floor) {
    std::vector<std::map<int, ops::IqExpertCodecPair>> layers(40);
    std::ifstream file(path);
    int layer = 0, expert = 0;
    std::string gate_up, down;
    while (file >> layer >> expert >> gate_up >> down) {
        layers.at(static_cast<std::size_t>(layer))[expert] = {
            static_cast<ops::IqExpertCodec>(codec_index(gate_up)),
            static_cast<ops::IqExpertCodec>(codec_index(down))};
    }
    ds::ExpertInventory inventory;
    auto& files                = inventory.files;
    files.profile              = "decomp";
    files.hot_mirror_min_bytes = mirror_floor;
    files.mixed_layers.emplace();
    std::int32_t first   = 0;
    std::uint64_t offset = 4096;
    for (std::size_t l = 0; l < layers.size(); ++l) {
        std::vector<std::int32_t> rows;
        std::int32_t row = 0;
        for (const auto& [id, pair] : layers[l]) {
            rows.insert(rows.end(), {id, row, row});
            ++row;
            const auto a = static_cast<std::uint64_t>(ops::iq_gate_up_plane_bytes(pair.gate_up));
            const auto b = static_cast<std::uint64_t>(ops::iq_down_plane_bytes(pair.down));
            files.mixed_layers->at(l).push_back({{offset, a}, {offset + a, b}, pair});
            offset += a + b;
            inventory.counts.push_back(ds::kFullRouteCounts1214[l * ds::kCheckpointExperts +
                                                                static_cast<std::size_t>(id)]);
        }
        files.active[l] = ds::bind_separate_layer(rows, first);
        first += row;
    }
    return inventory;
}

ds::PairExpertPlacementModel server_model() {
    ds::PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = 13e9;
    model.hot.link_bytes_per_second     = 13e9;
    return model;
}

double round_ms(const ds::ExpertInventory& inventory, const ds::ExpertPlacementPlan& plan,
                std::int32_t columns, bool launches = true) {
    auto model = server_model();
    model.rounds.fill({columns, 0.25});
    if (!launches) {
        model.mixed_projection_launch_seconds.fill(0.0);
        model.mixed_helper_epilogue_launch_seconds.fill(0.0);
    }
    return 1e3 * ds::model_decomp_placement(inventory.files, plan, inventory.counts, model)
                     .decode_seconds;
}

// Expected distinct experts and gigabytes read per round on each card.
void print_reads(const ds::ExpertInventory& inventory, const ds::ExpertPlacementPlan& plan,
                 std::int32_t columns) {
    std::array<double, 3> hits{}, bytes{}, raised_hits{};
    std::array<int, 3> mxb3{}, mxfp4{};
    std::size_t slot = 0;
    for (std::size_t layer = 0; layer < 40; ++layer) {
        const auto records = inventory.files.layer_records(layer);
        double total       = 0;
        for (std::size_t e = 0; e < records.size(); ++e) {
            total += static_cast<double>(inventory.counts[slot + e]);
        }
        for (const auto& record : records) {
            const double q = std::min(1.0, 6 * static_cast<double>(inventory.counts[slot]) / total);
            const double h = 1 - std::pow(1 - q, columns);
            const auto tier        = plan.tiers[slot];
            const std::size_t side = tier == ds::ExpertTier::Device   ? 0
                                     : tier == ds::ExpertTier::Helper ? 1
                                                                      : 2;
            hits[side] += h;
            const bool native = record.codecs.gate_up == ops::IqExpertCodec::Mxfp4;
            const bool raised = native || record.codecs.gate_up == ops::IqExpertCodec::Mxb3;
            raised_hits[side] += raised ? h : 0.0;
            (native ? mxfp4 : mxb3)[side] += raised ? 1 : 0;
            bytes[side] += 1e-9 * h * static_cast<double>(record.gate_up.bytes + record.down.bytes);
            ++slot;
        }
    }
    std::printf("   T=%-2d hits %.0f/%.0f/%.0f GB %.2f/%.2f/%.2f", columns, hits[0], hits[1],
                hits[2], bytes[0], bytes[1], bytes[2]);
    std::printf(" raised hits %.0f/%.0f/%.0f", raised_hits[0], raised_hits[1], raised_hits[2]);
    if (columns == 5) {
        std::printf(" mxb3 %d/%d/%d mxfp4 %d/%d/%d", mxb3[0], mxb3[1], mxb3[2], mxfp4[0], mxfp4[1],
                    mxfp4[2]);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto costs = read_costs(argv[1]);
        bool measured    = false;
        std::string base;
        std::uint64_t mirror_floor = 0;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plan-measured") {
                measured = true;
                continue;
            }
            if (arg == "--as") {
                base = argv[++i];
                continue;
            }
            const auto split = arg.find('=');
            const auto name = arg.substr(0, split), path = arg.substr(split + 1);
            ds::ExpertInventory inventory;
            if (path.ends_with(".ninfer")) {
                const ninfer::artifact::Reader reader(path);
                inventory    = ds::bind_expert_inventory(reader, "decomp", "");
                mirror_floor = inventory.files.hot_mirror_min_bytes;
            } else {
                inventory = read_list(path, mirror_floor);
            }
            const auto compiled = inventory.files.helper_codecs;
            // Which of the MXB3 and MXFP4 records an R9700 may own.
            enum class Pins { Both, Mxfp4, None };
            for (const auto pins : {Pins::Both, Pins::Mxfp4, Pins::None}) {
                if (pins != Pins::Both && !inventory.files.mixed_layers) { continue; }
                inventory.files.helper_codecs = compiled;
                if (inventory.files.mixed_layers) {
                    auto& helper                 = inventory.files.helper_codecs;
                    helper[codec_index("mxb3")]  = pins != Pins::Both;
                    helper[codec_index("mxfp4")] = pins == Pins::None;
                }
                for (const auto mode : {ds::ExpertPairPlacementMode::RankedMirrors,
                                        ds::ExpertPairPlacementMode::LayerBalanced}) {
                    measured ? use_costs(costs) : use_server_factors();
                    const auto plan = ds::plan_decomp_placement(inventory.files, inventory.counts,
                                                                kBudgets, server_model(), mode);
                    use_server_factors();
                    const double server =
                        1e3 * ds::model_decomp_placement(inventory.files, plan, inventory.counts,
                                                         server_model())
                                  .decode_seconds;
                    use_costs(costs);
                    std::printf(
                        "%-14s %-8s %-8s n=%zu server-model %.3f | ms at T=1 %.2f T=5 %.2f "
                        "T=13 %.2f | without launches %.2f %.2f",
                        name.c_str(),
                        pins == Pins::Both    ? "pinned"
                        : pins == Pins::Mxfp4 ? "mxfp4pin"
                                              : "released",
                        mode == ds::ExpertPairPlacementMode::RankedMirrors ? "ranked" : "balanced",
                        inventory.counts.size(), server, round_ms(inventory, plan, 1),
                        round_ms(inventory, plan, 5), round_ms(inventory, plan, 13),
                        round_ms(inventory, plan, 5, false), round_ms(inventory, plan, 13, false));
                    print_reads(inventory, plan, 5);
                    print_reads(inventory, plan, 13);
                    if (!base.empty() && inventory.files.mixed_layers) {
                        // The same owners, but every raised record read at the base's codec.
                        auto control        = inventory;
                        const auto other    = read_list(base, mirror_floor);
                        std::size_t changed = 0;
                        for (std::size_t l = 0; l < 40; ++l) {
                            const auto& from = other.files.active[l].records;
                            for (std::size_t e = 0; e < control.files.active[l].records.size();
                                 ++e) {
                                const auto id = control.files.active[l].records[e].source_id;
                                const auto at =
                                    std::ranges::find(from, id, &ds::ExpertReference::source_id);
                                if (at == from.end()) { throw std::runtime_error("base lacks ID"); }
                                control.files.mixed_layers->at(l).at(e) =
                                    other.files.mixed_layers->at(l).at(
                                        static_cast<std::size_t>(at - from.begin()));
                                ++changed;
                            }
                        }
                        std::printf(" | same owners, base codecs (%zu): T=5 %.2f T=13 %.2f",
                                    changed, round_ms(control, plan, 5),
                                    round_ms(control, plan, 13));
                    }
                    std::printf("\n");
                }
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert_time: %s\n", error.what());
        return 1;
    }
}
