#pragma once

#include "ninfer/targets/deepseek_v4_1_flash/checkpoint.h"

// Loads a deepseek-v4.1-flash/gsq-rco-coder .ninfer artifact
// (docs/maintainer/deepseek-v4.1-flash-artifact.md) into the storage behind a ModelView.

#include "targets/deepseek_v4_1_flash/impl/engram/hash.h"
#include "targets/deepseek_v4_1_flash/impl/load/expert_inventory.h"
#include "targets/deepseek_v4_1_flash/impl/load/expert_record_file.h"
#include "targets/deepseek_v4_1_flash/impl/model_view.h"

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::deepseek_v4_1_flash {

// Where layer L's routed-expert records lie in the artifact: the gate|up and down tensors
// (`routed_experts/gate_up` [192, 4608, 5120] and `routed_experts/down` [192, 5120, 2304]), each
// 192 planes of its codec in expert order. Expert e's record is plane e of gate_up followed by
// plane e of down (ninfer/ops/iq_expert_record.h).
struct ExpertLayerFiles {
    artifact::FileRange gate_up;
    artifact::FileRange down;
    ops::IqExpertCodecPair codecs;

    // Return the exact two slices for a physical tensor slot, or throw on an invalid slot.
    [[nodiscard]] ExpertRecordFile record(std::size_t slot) const;
};

struct ExpertRecordFiles {
    std::filesystem::path artifact;
    std::array<ExpertLayerFiles, kLayers> layers;
    std::array<ExpertLayerFiles, kLayers> extra_layers;
    std::array<ExpertLayerFiles, kLayers> native_layers;
    std::array<LayerExperts, kLayers> active;
    // A typed decomp inventory: every router row's selected pair and file ranges. Marked packs
    // always have one; an unmarked pack gets one when its MXFP4 records may leave the primary.
    std::optional<std::array<std::vector<ExpertRecordFile>, kLayers>> mixed_layers;

    // The slots of a typed inventory's codecs in the mixed schedule. Throws std::invalid_argument
    // for more than ops::kIqPackCodecs codecs.
    [[nodiscard]] ops::IqCodecSlots codec_slots() const {
        ops::IqCodecSet used{};
        if (mixed_layers) {
            for (const auto& layer : *mixed_layers) {
                for (const auto& file : layer) {
                    used.at(static_cast<std::size_t>(file.codecs.gate_up)) = true;
                    used.at(static_cast<std::size_t>(file.codecs.down))    = true;
                }
            }
        }
        return ops::iq_codec_slots(used);
    }

    // Resolve a layer in compact router order. Legacy extra planes omit native overlays.
    [[nodiscard]] std::vector<ExpertRecordFile> layer_records(std::size_t layer) const;

    // Whether both planes are source MXFP4, which the primary's homogeneous schedule launches
    // apart from the layer's IQ pair.
    [[nodiscard]] bool native_record(std::size_t layer, std::size_t row) const {
        constexpr ops::IqExpertCodecPair native{ops::IqExpertCodec::Mxfp4,
                                                ops::IqExpertCodec::Mxfp4};
        return mixed_layers ? mixed_layers->at(layer).at(row).codecs == native
                            : active.at(layer).records.at(row).native_slot >= 0;
    }

    // Typed inventories only: active rows, in compact order, that the primary must own. Empty when
    // no record is pinned.
    std::vector<bool> primary_pins;
    // The codecs a helper bank may hold; tests can admit a codec before it has gfx1201 kernels.
    ops::IqCodecSet helper_codecs = ops::kIqHelperCodecs;

    // Whether the primary must own the row's record: it is pinned, a helper cannot read it, or it
    // is a source MXFP4 record of an inventory without typed rows.
    [[nodiscard]] bool primary_only(std::size_t layer, std::size_t row) const {
        if (!mixed_layers) { return native_record(layer, row); }
        const auto slot = static_cast<std::size_t>(active.at(layer).active_offset) + row;
        return (!primary_pins.empty() && primary_pins.at(slot)) ||
               !ops::iq_reads_pair(helper_codecs, mixed_layers->at(layer).at(row).codecs);
    }

    std::string_view profile           = "native";
    std::uint64_t hot_mirror_min_bytes = 0;

    [[nodiscard]] bool profiled() const noexcept { return profile != "native"; }

    [[nodiscard]] bool expanded() const noexcept { return profiled() && profile != "cal1"; }

    // The DSpark stages' records (`dspark/stages/s/routed_experts/{gate_up,down}`, 64 MXFP4 planes
    // each), present with the companion.
    std::optional<std::array<ExpertLayerFiles, kDsparkStages>> dspark;
};

// The binding result the constructor materializes (load/model.cpp).
struct BoundModel;

// The routed-expert half of the binding result, with the placement counts of its active rows.
struct ExpertInventory {
    ExpertRecordFiles files;
    std::vector<std::uint64_t> counts;
};

/**
 * Binds the whole artifact as LoadedModel does and returns the selected expert inventory, without
 * a device. `primary_pins` (--expert-primary-pins) names the decomp records the 5090 must own:
 *   empty or auto  every source MXFP4 record of an unmarked pack, and of a marked one every record
 *                  with a plane whose codec is not IqExpertCodecTraits::helper_default
 *   none           no record
 *   a file         one `layer:source` per line; blank lines and lines starting with # are skipped
 * Every value but auto needs the decomp profile. `placement_counts` (--expert-placement-counts,
 * SHA256:FILE) replaces the compiled route counts of the decomp profile: one `layer:source count`
 * per line, comments as above, for exactly the experts of the pack. Throws
 * artifact::ArtifactError as LoadedModel does and std::invalid_argument for an unusable pin or
 * count list or a pack with more codecs than the mixed schedule has slots.
 */
[[nodiscard]] ExpertInventory bind_expert_inventory(const artifact::Reader& reader,
                                                    std::string_view profile          = {},
                                                    std::string_view primary_pins     = {},
                                                    std::string_view placement_counts = {});

/**
 * Reads the counts that `pinned_file`, the value SHA256:FILE of --expert-placement-counts, gives
 * the active rows of a bound decomp pack, in slot order. Throws std::invalid_argument for an
 * unreadable file, contents without the given lowercase hexadecimal SHA-256, a malformed line, an
 * expert that the pack lacks or that has two counts, and an expert of the pack without a count.
 */
[[nodiscard]] std::vector<std::uint64_t> read_placement_counts(const ExpertRecordFiles& experts,
                                                               std::string_view pinned_file);

/**
 * The resident dense model: every tensor of Sections 5 and 6 in device memory, except the token
 * embedding (device-mapped pinned host memory, read one row per token). The routed-expert
 * records are not loaded; the object keeps their file ranges (ExpertRecordFiles) for the
 * Program's placement. The Engram hash constants are read into an EngramHash, and the
 * `tensor-sha256-v1` identity of the four Engram tensors (the tier file's `artifact_binding`) is
 * computed. The frontend vocabulary resource is retained as host bytes.
 *
 * Construction accepts only deepseek-v4.1-flash/gsq-rco-coder, binds every one of the artifact's
 * 968 objects by its documented name, format, layout and shape (the expert codecs of each layer
 * included) and, when `dspark/main_proj` is present, the 78 objects of the DSpark companion
 * (Section 10; a partial companion leaves objects unbound and is rejected), and throws
 * artifact::ArtifactError for another identity or a missing, extra or mismatched object; I/O,
 * allocation and CUDA failures propagate. The reader must outlive the constructor only. A non-null
 * `progress` receives the materializer's "weights" phase. The views stay valid while the object
 * lives; it is not movable because ModelView points into its storage.
 */
class LoadedModel {
public:
    LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                artifact::LoadProgress* progress = nullptr, std::string_view expert_profile = {},
                std::string_view expert_primary_pins     = {},
                std::string_view expert_placement_counts = {});

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    [[nodiscard]] const ModelView& view() const noexcept { return view_; }

    [[nodiscard]] Checkpoint checkpoint() const noexcept { return checkpoint_; }

    // The route counts that place the packed experts: compiled, or of the given counts file.
    [[nodiscard]] std::span<const std::uint64_t> expert_counts() const noexcept {
        return expert_counts_;
    }

    [[nodiscard]] const EngramHash& engram_hash() const noexcept { return engram_hash_; }

    // The content identity an Engram tier file must name as its artifact_binding.
    [[nodiscard]] const std::string& engram_binding() const noexcept { return engram_binding_; }

    [[nodiscard]] const ExpertRecordFiles& expert_records() const noexcept { return experts_; }

    // Selects only tensors that belong to the running profile and enabled companion.
    [[nodiscard]] std::string continuation_content_identity(const artifact::Reader& reader,
                                                            bool dspark) const;

    // frontend/bpe_vocabulary.json (Section 4).
    [[nodiscard]] const std::string& bpe_vocabulary_json() const noexcept { return vocabulary_; }

    [[nodiscard]] const artifact::MaterializationStats& materialization_stats() const noexcept {
        return dense_.stats();
    }

private:
    LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                artifact::LoadProgress* progress, BoundModel bound,
                std::string_view expert_placement_counts);

    Checkpoint checkpoint_;
    std::vector<std::uint64_t> expert_counts_;
    artifact::MaterializedArtifact dense_;
    ModelView view_{};
    EngramHash engram_hash_;
    std::string engram_binding_;
    ExpertRecordFiles experts_;
    std::string vocabulary_;
};

} // namespace ninfer::targets::deepseek_v4_1_flash
