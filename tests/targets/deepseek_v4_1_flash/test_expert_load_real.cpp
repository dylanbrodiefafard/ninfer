// Host-only check of the decomp load and placement path on a real artifact: binding, placement on
// the production budgets, ownership, upload planning and, with a pack receipt, the bytes that
// startup would stream into each record. It prints the owner and mirror digests of every mode,
// which identify a placement across builds, and needs no GPU.
//
//   ninfer_deepseek_v4_1_flash_expert_load_real_test ARTIFACT [RECEIPT.json] [--pins auto|none|...]

#include "artifact/reader.h"
#include "targets/deepseek_v4_1_flash/impl/load/model.h"
#include "targets/deepseek_v4_1_flash/impl/runtime/expert_placement.h"

#include <nlohmann/json.hpp>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ds  = ninfer::targets::deepseek_v4_1_flash;
namespace ops = ninfer::ops;

namespace {

// The 1214 pack's usable bytes per card at the production settings.
constexpr std::array<std::uint64_t, 3> kBudgets{17'592'673'884, 32'473'200'384, 32'473'200'384};

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

std::string sha256(std::span<const std::byte> bytes) {
    std::array<unsigned char, 32> digest{};
    require(EVP_Digest(bytes.data(), bytes.size(), digest.data(), nullptr, EVP_sha256(), nullptr) ==
                1,
            "SHA-256 failed");
    std::string hex;
    for (const auto byte : digest) {
        constexpr std::string_view digits = "0123456789abcdef";
        hex.push_back(digits[byte >> 4]);
        hex.push_back(digits[byte & 15]);
    }
    return hex;
}

unsigned long long digest(const auto& map) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const auto item : map) {
        hash = (hash ^ static_cast<std::uint8_t>(item)) * 0x100000001b3ULL;
    }
    return hash;
}

const char* mode_name(ds::ExpertPairPlacementMode mode) {
    switch (mode) {
    case ds::ExpertPairPlacementMode::RankedMirrors:
        return "ranked";
    case ds::ExpertPairPlacementMode::Interleaved:
        return "interleaved";
    case ds::ExpertPairPlacementMode::LayerBalanced:
        return "layer-balanced";
    default:
        throw std::logic_error("unlisted placement mode");
    }
}

void check_placement(const ds::ExpertInventory& inventory, ds::ExpertPairPlacementMode mode,
                     const char* helpers) {
    const auto& files = inventory.files;
    ds::PairExpertPlacementModel model;
    model.primary_link_bytes_per_second = 13e9;
    model.hot.link_bytes_per_second     = 13e9;
    const auto plan = ds::plan_decomp_placement(files, inventory.counts, kBudgets, model, mode);
    ds::require_profile_capacity(plan, kBudgets, files.profile, files.hot_mirror_min_bytes);
    const auto owner = ds::expert_ownership(plan, 2, &files);
    // Every record lies inside its owner's bank and overlaps no other record there.
    std::array<std::vector<std::array<std::uint64_t, 2>>, 3> spans;
    std::array<std::size_t, 3> mxfp4{};
    std::size_t slot = 0;
    for (std::size_t layer = 0; layer < files.active.size(); ++layer) {
        for (const auto& file : files.layer_records(layer)) {
            const auto tier = plan.tiers.at(slot);
            require(tier != ds::ExpertTier::Host, "a decomp record reached the host");
            const std::size_t side = tier == ds::ExpertTier::Device   ? 0
                                     : tier == ds::ExpertTier::Helper ? 1
                                                                      : 2;
            const auto bytes       = file.gate_up.bytes + file.down.bytes;
            spans[side].push_back({owner.offsets.at(slot), owner.offsets.at(slot) + bytes});
            mxfp4[side] +=
                static_cast<std::size_t>(file.codecs.gate_up == ops::IqExpertCodec::Mxfp4 ||
                                         file.codecs.down == ops::IqExpertCodec::Mxfp4);
            ++slot;
        }
    }
    for (std::size_t side = 0; side < spans.size(); ++side) {
        std::ranges::sort(spans[side]);
        for (std::size_t i = 1; i < spans[side].size(); ++i) {
            require(spans[side][i - 1][1] <= spans[side][i][0], "two records share bank bytes");
        }
        require(spans[side].empty() || spans[side].back()[1] <= kBudgets[side],
                "a record lies beyond its card's budget");
    }
    std::size_t mixed_layers = 0;
#ifdef NINFER_ENABLE_HIP_EXPERT_HELPER
    if (files.mixed_layers) {
        const auto dispatch = ds::plan_mixed_dispatch(files, plan, model);
        mixed_layers        = static_cast<std::size_t>(
            std::ranges::count_if(dispatch.layers, [](const auto& entry) { return entry.mixed; }));
    }
#endif
    const auto time = ds::model_decomp_placement(files, plan, inventory.counts, model);
    std::printf("helpers=%s split=%s owner=%016llx hot=%016llx cold=%016llx bytes=%llu/%llu/%llu "
                "mirrors=%llu/%llu mxfp4=%zu/%zu/%zu mixed_layers=%zu decode_ms=%.4f "
                "prefill_us=%.3f\n",
                helpers, mode_name(mode), digest(plan.tiers), digest(plan.mirrors[0]),
                digest(plan.mirrors[1]), static_cast<unsigned long long>(plan.device_bytes),
                static_cast<unsigned long long>(plan.helper_bytes),
                static_cast<unsigned long long>(plan.cold_helper_bytes),
                static_cast<unsigned long long>(plan.mirror_bytes[0]),
                static_cast<unsigned long long>(plan.mirror_bytes[1]), mxfp4[0], mxfp4[1], mxfp4[2],
                mixed_layers, 1e3 * time.decode_seconds, 1e6 * time.prefill_seconds_per_column);
}

struct Plane {
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

// Every plane of every record is streamed once; `planes` receives its file range by slot and part.
std::vector<std::array<Plane, 2>> check_upload(const ds::ExpertInventory& inventory) {
    const auto upload = ds::plan_expert_upload(inventory.files);
    std::vector<std::array<Plane, 2>> planes(inventory.counts.size());
    for (std::size_t i = 0; i < upload.runs.size(); ++i) {
        const auto& run   = upload.runs[i];
        const auto& range = upload.ranges[i];
        require(range.range.bytes == run.slots.size() * range.unit_bytes, "a run lost a plane");
        for (std::size_t j = 0; j < run.slots.size(); ++j) {
            if (run.slots[j] >= planes.size()) { continue; } // a DSpark stage's record
            auto& plane = planes[run.slots[j]][run.down ? 1 : 0];
            require(plane.bytes == 0, "a plane is streamed twice");
            plane = {range.range.offset + j * range.unit_bytes, range.unit_bytes};
        }
    }
    std::size_t slot = 0;
    for (std::size_t layer = 0; layer < inventory.files.active.size(); ++layer) {
        for (const auto& file : inventory.files.layer_records(layer)) {
            const auto& [gate_up, down] = planes[slot++];
            require(gate_up.offset == file.gate_up.offset && gate_up.bytes == file.gate_up.bytes &&
                        down.offset == file.down.offset && down.bytes == file.down.bytes,
                    "the upload reads another record's plane");
        }
    }
    return planes;
}

// The planes named by a mixed_decomp receipt have the codecs and bytes the pack tool wrote.
void check_receipt(const ninfer::artifact::Reader& reader, const ds::ExpertInventory& inventory,
                   const std::vector<std::array<Plane, 2>>& planes, const char* path) {
    std::ifstream file(path);
    const auto layers = nlohmann::json::parse(file).at("layers");
    std::vector<std::byte> bytes;
    std::map<std::string, std::size_t> pairs;
    for (std::size_t layer = 0; layer < inventory.files.active.size(); ++layer) {
        const auto& active  = inventory.files.active[layer];
        const auto& records = layers.at(layer).at("records");
        const auto selected = inventory.files.layer_records(layer);
        const auto kept     = std::ranges::count_if(
            records, [](const auto& record) { return record.at("new") != "dropped"; });
        require(static_cast<std::size_t>(kept) == active.records.size(),
                "the server binds another number of experts than the pack tool wrote");
        for (const auto& ref : active.records) {
            const auto& record = records.at(std::to_string(ref.source_id));
            const auto row     = static_cast<std::size_t>(ref.router_row);
            const auto codecs  = selected.at(row).codecs;
            const std::array names{ops::iq_codec_traits(codecs.gate_up).slug,
                                   ops::iq_codec_traits(codecs.down).slug};
            require(record.at("new").at(0).get<std::string>() == names[0] &&
                        record.at("new").at(1).get<std::string>() == names[1],
                    "a record was bound with other codecs than the pack tool wrote");
            constexpr std::array parts{"gate_up", "down"};
            for (std::size_t part = 0; part < parts.size(); ++part) {
                if (!record.contains(parts[part])) { continue; }
                const auto& plane =
                    planes.at(static_cast<std::size_t>(active.active_offset) + row)[part];
                bytes.resize(plane.bytes);
                static_cast<void>(reader.read_bytes(plane.offset, bytes));
                require(sha256(bytes) == record.at(parts[part]).at("sha256").get<std::string>(),
                        "layer " + std::to_string(layer) + " source " +
                            std::to_string(ref.source_id) + ": wrong plane bytes");
                ++pairs[std::string(names[0]) + "-" + std::string(names[1]) + "/" + parts[part]];
            }
        }
    }
    for (const auto& [name, count] : pairs) {
        std::printf("checked planes %s=%zu\n", name.c_str(), count);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const char* receipt = nullptr;
        std::string_view pins;
        for (int i = 2; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--pins" && i + 1 < argc) {
                pins = argv[++i];
            } else {
                receipt = argv[i];
            }
        }
        const char* path =
            argc > 1 ? argv[1] : std::getenv("NINFER_DEEPSEEK_V4_1_FLASH_DECOMP_WEIGHTS");
        if (path == nullptr) {
            std::printf("SKIP: no DeepSeek-V4.1-Flash decomp artifact\n");
            return 77;
        }
        const ninfer::artifact::Reader reader(path);
        auto inventory    = ds::bind_expert_inventory(reader, "decomp", pins);
        const auto planes = check_upload(inventory);
        for (const bool every_codec : {false, true}) {
            if (every_codec && !inventory.files.mixed_layers) { continue; }
            if (every_codec) {
                inventory.files.helper_codecs.fill(true);
                inventory.files.primary_pins.clear();
            }
            for (const auto mode : {ds::ExpertPairPlacementMode::RankedMirrors,
                                    ds::ExpertPairPlacementMode::Interleaved,
                                    ds::ExpertPairPlacementMode::LayerBalanced}) {
                check_placement(inventory, mode, every_codec ? "any-codec" : "as-pinned");
            }
        }
        if (receipt != nullptr) { check_receipt(reader, inventory, planes, receipt); }
        std::printf("OK expert load\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "expert load: %s\n", error.what());
        return 1;
    }
}
