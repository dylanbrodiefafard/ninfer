#pragma once

#include "targets/deepseek_v4_1_flash/impl/config.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

inline constexpr std::int32_t kCheckpointExperts = 384;
inline constexpr std::int32_t kCodeRouterStride  = ops::kIqCodeExpertsPerLayer;
inline constexpr std::int32_t kWideRouterStride  = ops::kIqExpertsPerLayer;
inline constexpr std::string_view kDecompMirrorFloor =
    "text/routed_experts/decomp_hot_mirror_min_bytes";
inline constexpr std::string_view kDecompCodecInventoryVersion =
    "text/routed_experts/decomp_codec_inventory_version";

// How a marked decomp profile stores its records: the value of its marker.
enum class DecompInventory : std::int32_t {
    // The profile extends the packed cal1 core. Codec buckets hold the extras and the core records
    // whose codecs differ from the layer's; the others are the core's own planes.
    SharedCore = 1,
    // The profile is the artifact's only one and names any 6 to 320 experts of a layer. Every
    // record lies in a codec bucket, and the artifact stores no core planes.
    Separate = 2,
};

// The codec pairs a marked decomp record may use: every pair of kIqExpertCodecs, ordered by gate|up
// and then down codec.
inline constexpr auto kDecompCodecPairs = [] {
    std::array<ops::IqExpertCodecPair, ops::kIqExpertCodecCount * ops::kIqExpertCodecCount> pairs{};
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        pairs[i] = {static_cast<ops::IqExpertCodec>(i / ops::kIqExpertCodecCount),
                    static_cast<ops::IqExpertCodec>(i % ops::kIqExpertCodecCount)};
    }
    return pairs;
}();

// The pair's name in bucket paths and startup reports, for example "iq1_m-iq2_xs".
[[nodiscard]] inline std::string codec_pair_name(ops::IqExpertCodecPair pair) {
    return std::string(ops::iq_codec_traits(pair.gate_up).slug) + "-" +
           std::string(ops::iq_codec_traits(pair.down).slug);
}

// Cal1 is the shared packed core. Expanded profiles own their router and the extras
// encoded with their own calibration; their slot numbers are local to that inventory.
struct ExpandedExpertProfile {
    std::string_view name;
    std::string_view extra_path;
    std::int32_t max_width;
};

inline constexpr std::array kExpandedExpertProfiles{
    ExpandedExpertProfile{"code", "routed_experts/extra/", kCodeRouterStride},
    ExpandedExpertProfile{"decomp", "routed_experts/decomp_extra/", kWideRouterStride},
};
inline constexpr std::array<std::int32_t, kLayers> kCodeWidths{
    198, 200, 198, 201, 198, 198, 201, 199, 195, 200, 194, 196, 200, 201,
    199, 198, 198, 193, 195, 193, 198, 197, 194, 193, 195, 197, 194, 197,
    197, 195, 199, 195, 195, 198, 194, 195, 194, 193, 193, 193,
};

// Audited v4 extra-1p5 source IDs, in the physical extra-plane order of each layer.
inline constexpr std::array<std::int32_t, 181> kCodeExtraIds{
    70,  157, 212, 226, 281, 330, 12,  46,  66,  125, 221, 272, 292, 306, 33,  69,  109, 131, 225,
    334, 6,   21,  42,  70,  108, 128, 133, 198, 373, 32,  159, 190, 239, 266, 281, 66,  190, 259,
    345, 359, 375, 71,  83,  127, 161, 186, 218, 256, 266, 354, 1,   165, 238, 254, 335, 371, 372,
    182, 275, 371, 49,  71,  84,  152, 206, 233, 239, 268, 288, 298, 135, 165, 232, 367, 52,  88,
    98,  128, 290, 348, 360, 361, 4,   67,  101, 111, 123, 197, 256, 261, 300, 58,  69,  75,  134,
    159, 183, 235, 119, 217, 268, 300, 363, 379, 8,   53,  88,  101, 246, 377, 18,  0,   10,  370,
    247, 9,   118, 227, 242, 273, 371, 25,  74,  122, 257, 346, 99,  113, 302, 90,  223, 243, 64,
    76,  118, 178, 259, 229, 344, 57,  94,  270, 334, 349, 23,  52,  117, 354, 368, 142, 183, 301,
    15,  34,  58,  235, 293, 314, 371, 177, 189, 228, 98,  196, 372, 32,  45,  161, 166, 172, 332,
    228, 364, 113, 132, 285, 241, 314, 209, 363, 378,
};

struct ExpertReference {
    std::int32_t source_id;
    std::int32_t physical_slot; // Core planes first; extra planes start at kExperts. The router
                                // row in a separate inventory, which has no core.
    std::int32_t router_row;
    std::int32_t native_slot = -1; // Selected source MXFP4 overlay, if any.
};

struct LayerExperts {
    std::int32_t active_offset = 0;
    std::int32_t router_stride = kExperts;
    std::vector<ExpertReference> records;
};

// Validates the on-disk relation before it can be used for I/O or device materialization.
// Each row is (source ID, physical slot, router row); its ordinal is the local route ID.
// Physical slots hold the packed core then the ascending extra IDs. The router sorts the union.
// With exactly as many rows as physical IDs, unique references cover every slot.
[[nodiscard]] inline LayerExperts bind_profile_layer(std::span<const std::int32_t, kExperts> core,
                                                     std::span<const std::int32_t> extra,
                                                     std::span<const std::int32_t> rows,
                                                     std::int32_t width,
                                                     std::int32_t active_offset) {
    if (width < kExperts || width > kWideRouterStride ||
        extra.size() != static_cast<std::size_t>(width - kExperts) ||
        rows.size() != 3 * static_cast<std::size_t>(width) || !std::ranges::is_sorted(extra)) {
        throw std::invalid_argument("DeepSeek 1214 expert inventory: inconsistent profile extents");
    }
    std::array<std::int32_t, kCheckpointExperts> slots;
    slots.fill(-1);
    const auto add = [&](std::span<const std::int32_t> ids, std::int32_t offset) {
        for (const auto id : ids) {
            if (id < 0 || id >= kCheckpointExperts || slots[id] != -1) {
                throw std::invalid_argument(
                    "DeepSeek 1214 expert inventory: invalid physical source ID");
            }
            slots[id] = offset++;
        }
    };
    add(core, 0);
    add(extra, kExperts);
    LayerExperts result{.active_offset = active_offset,
                        .router_stride =
                            width <= kCodeRouterStride ? kCodeRouterStride : kWideRouterStride,
                        .records = {}};
    result.records.reserve(static_cast<std::size_t>(width));
    std::int32_t last = -1;
    for (std::int32_t row = 0; row < width; ++row) {
        const auto index = 3 * static_cast<std::size_t>(row);
        const auto id    = rows[index];
        const auto slot  = rows[index + 1];
        if (id <= last || id >= kCheckpointExperts || slot < 0 || slots[id] != slot ||
            rows[index + 2] != row) {
            throw std::invalid_argument(
                "DeepSeek 1214 expert inventory: invalid profile router reference");
        }
        result.records.push_back({id, slot, row});
        last = id;
    }
    return result;
}

// The rows of a separate inventory: (source ID, router row, router row) in ascending ID order.
[[nodiscard]] inline LayerExperts bind_separate_layer(std::span<const std::int32_t> rows,
                                                      std::int32_t active_offset) {
    const auto width = static_cast<std::int32_t>(rows.size() / 3);
    if (rows.size() % 3 != 0 || width < ops::kIqMinExpertsPerLayer || width > kWideRouterStride) {
        throw std::invalid_argument("DeepSeek 1214 expert inventory: invalid separate extent");
    }
    LayerExperts result{.active_offset = active_offset,
                        .router_stride =
                            width <= kCodeRouterStride ? kCodeRouterStride : kWideRouterStride,
                        .records = {}};
    result.records.reserve(static_cast<std::size_t>(width));
    std::int32_t last = -1;
    for (std::int32_t row = 0; row < width; ++row) {
        const auto index = 3 * static_cast<std::size_t>(row);
        const auto id    = rows[index];
        if (id <= last || id >= kCheckpointExperts || rows[index + 1] != row ||
            rows[index + 2] != row) {
            throw std::invalid_argument(
                "DeepSeek 1214 expert inventory: invalid separate router reference");
        }
        result.records.push_back({id, row, row});
        last = id;
    }
    return result;
}

} // namespace ninfer::targets::deepseek_v4_1_flash
